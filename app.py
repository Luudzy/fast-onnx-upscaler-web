import io
import os
import re
import time
import uuid
import tempfile
import threading
import gc
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps
from flask import Flask, jsonify, request, send_file, send_from_directory
import onnxruntime as ort

app = Flask(__name__, static_folder='.')
app.config['MAX_CONTENT_LENGTH'] = 128 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / 'models'
MODELS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR = BASE_DIR / '.upscale_cache'
OUTPUT_DIR.mkdir(exist_ok=True)

# DirectML requires sequential execution and does not support memory patterns.
SESSION_OPTIONS = ort.SessionOptions()
SESSION_OPTIONS.enable_mem_pattern = False
SESSION_OPTIONS.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
SESSION_OPTIONS.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

AVAILABLE_PROVIDERS = ort.get_available_providers()
PREFERRED_PROVIDERS = [p for p in ('DmlExecutionProvider', 'CPUExecutionProvider') if p in AVAILABLE_PROVIDERS]
if not PREFERRED_PROVIDERS:
    PREFERRED_PROVIDERS = AVAILABLE_PROVIDERS

sessions = {}
sessions_lock = threading.Lock()
jobs = {}
jobs_lock = threading.Lock()
executor = ThreadPoolExecutor(max_workers=1)  # evita duas inferências disputando VRAM


def safe_model_name(name: str) -> str:
    if not name:
        raise ValueError('Nenhum modelo selecionado.')
    clean = os.path.basename(name)
    if clean != name or not clean.lower().endswith('.onnx'):
        raise ValueError('Nome de modelo inválido.')
    path = (MODELS_DIR / clean).resolve()
    if path.parent != MODELS_DIR.resolve() or not path.is_file():
        raise FileNotFoundError(f'Modelo não encontrado: {clean}')
    return clean


def human_model_name(filename: str) -> str:
    stem = Path(filename).stem.replace('_', ' ').replace('-', ' ')
    return re.sub(r'\s+', ' ', stem).strip().title()


def list_available_models():
    return [
        {'id': p.name, 'name': human_model_name(p.name), 'size_mb': round(p.stat().st_size / 1048576, 1)}
        for p in sorted(MODELS_DIR.glob('*.onnx'), key=lambda x: x.name.lower())
    ]


def get_session(model_filename: str):
    model_filename = safe_model_name(model_filename)
    with sessions_lock:
        if model_filename not in sessions:
            sessions[model_filename] = ort.InferenceSession(
                str(MODELS_DIR / model_filename),
                sess_options=SESSION_OPTIONS,
                providers=PREFERRED_PROVIDERS,
            )
        return sessions[model_filename]


def dimension_to_json(value):
    return value if isinstance(value, int) else None


def model_info(model_filename: str):
    session = get_session(model_filename)
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    ishape = list(inp.shape)
    oshape = list(out.shape)
    scale = None
    try:
        ih, iw = ishape[-2], ishape[-1]
        oh, ow = oshape[-2], oshape[-1]
        if all(isinstance(v, int) and v > 0 for v in (ih, iw, oh, ow)):
            sy, sx = oh / ih, ow / iw
            if abs(sx - sy) < 1e-6:
                scale = sx
    except Exception:
        pass
    return {
        'id': model_filename,
        'name': human_model_name(model_filename),
        'input_name': inp.name,
        'input_type': inp.type,
        'input_shape': [dimension_to_json(v) for v in ishape],
        'output_shape': [dimension_to_json(v) for v in oshape],
        'scale': scale,
        'providers': session.get_providers(),
    }


def image_to_tensor(img: Image.Image, dtype):
    arr = np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return arr.astype(dtype, copy=False)


def output_to_image(raw_output):
    # Esperado: NCHW ou CHW.
    arr = raw_output[0] if raw_output.ndim == 4 else raw_output
    if arr.ndim != 3:
        raise ValueError(f'Formato de saída não suportado: {raw_output.shape}')
    arr = np.transpose(arr.astype(np.float32), (1, 2, 0))
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode='RGB')


def infer_one(session, img: Image.Image):
    inp = session.get_inputs()[0]
    dtype = np.float16 if 'float16' in inp.type else np.float32
    tensor = image_to_tensor(img, dtype)
    raw = session.run(None, {inp.name: tensor})[0]
    return output_to_image(raw)


def static_hw(session):
    shape = list(session.get_inputs()[0].shape)
    if len(shape) < 4:
        return None
    h, w = shape[-2], shape[-1]
    if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
        return h, w
    return None


def pad_for_static_input(img: Image.Image, target_h: int, target_w: int):
    w, h = img.size
    if w > target_w or h > target_h:
        raise ValueError(f'O modelo exige entrada fixa {target_w}x{target_h}; tile recebido {w}x{h}.')
    right = target_w - w
    bottom = target_h - h
    if right == 0 and bottom == 0:
        return img, (w, h)
    # reflect é ideal, mas PIL não oferece reflect diretamente; edge evita halo preto.
    arr = np.asarray(img)
    arr = np.pad(arr, ((0, bottom), (0, right), (0, 0)), mode='edge')
    return Image.fromarray(arr), (w, h)


def update_job(job_id, **fields):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(fields)


def _build_padded_source(img: Image.Image, core_w: int, core_h: int, overlap: int):
    """Cria uma imagem com padding de borda para que TODOS os tiles tenham a mesma shape.

    Isso é especialmente importante no DirectML: modelos com dimensões dinâmicas podem
    compilar/otimizar o grafo para uma shape e falhar em um tile de borda menor com
    HRESULT 0x80070057 em operações como Add/Concat.
    """
    width, height = img.size
    cols = max(1, (width + core_w - 1) // core_w)
    rows = max(1, (height + core_h - 1) // core_h)
    covered_w = cols * core_w
    covered_h = rows * core_h

    pad_left = overlap
    pad_top = overlap
    pad_right = overlap + (covered_w - width)
    pad_bottom = overlap + (covered_h - height)

    arr = np.asarray(img.convert('RGB'))
    # edge é previsível e funciona inclusive em imagens minúsculas, ao contrário de reflect.
    arr = np.pad(
        arr,
        ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
        mode='edge',
    )
    return Image.fromarray(arr, mode='RGB'), cols, rows


def process_tiled(job_id, input_path, model_filename, tile_size, overlap, output_format, quality):
    started = time.perf_counter()
    effective_core = None
    fixed = None
    try:
        session = get_session(model_filename)
        img = ImageOps.exif_transpose(Image.open(input_path)).convert('RGB')
        width, height = img.size
        fixed = static_hw(session)

        requested_tile = max(64, min(int(tile_size), 1024))
        overlap = max(0, int(overlap))

        if fixed:
            input_h, input_w = fixed
            # O overlap faz parte da entrada do modelo; o centro útil precisa continuar positivo.
            max_overlap = max(0, min(input_w, input_h) // 4)
            overlap = min(overlap, max_overlap)
            core_w = input_w - (2 * overlap)
            core_h = input_h - (2 * overlap)
            if core_w < 16 or core_h < 16:
                raise ValueError(
                    f'Overlap {overlap}px é grande demais para a entrada fixa '
                    f'{input_w}x{input_h} do modelo.'
                )
            infer_w, infer_h = input_w, input_h
            # Em input estático, a shape do modelo manda; o seletor de tile não pode alterá-la.
            effective_core = min(core_w, core_h)
        else:
            # tile_size representa o núcleo útil. O tensor enviado ao modelo inclui o contexto.
            core_w = core_h = requested_tile
            overlap = min(overlap, max(0, requested_tile // 3))
            infer_w = core_w + (2 * overlap)
            infer_h = core_h + (2 * overlap)
            effective_core = requested_tile

        padded_img, cols, rows = _build_padded_source(img, core_w, core_h, overlap)
        total = cols * rows
        done = 0
        output_canvas = None
        scale_x = scale_y = None

        update_job(
            job_id,
            state='running',
            progress=1,
            total_tiles=total,
            done_tiles=0,
            message=f'Preparando {total} tile(s) em shape fixa {infer_w}×{infer_h}…',
            input_width=width,
            input_height=height,
            effective_tile=effective_core,
            inference_width=infer_w,
            inference_height=infer_h,
            overlap=overlap,
        )

        for row in range(rows):
            for col in range(cols):
                core_x = col * core_w
                core_y = row * core_h
                actual_core_w = min(core_w, width - core_x)
                actual_core_h = min(core_h, height - core_y)

                # Como a fonte já foi padded, TODAS as crops têm infer_w × infer_h.
                # A imagem original começa em (overlap, overlap), então o tile de contexto
                # para o núcleo em core_x/core_y começa exatamente em core_x/core_y.
                tile = padded_img.crop((
                    core_x,
                    core_y,
                    core_x + infer_w,
                    core_y + infer_h,
                ))

                if tile.size != (infer_w, infer_h):
                    raise RuntimeError(
                        f'Falha interna no tiling: esperado {infer_w}x{infer_h}, recebido '
                        f'{tile.width}x{tile.height}.'
                    )

                out_tile = infer_one(session, tile)

                current_scale_x = out_tile.width / infer_w
                current_scale_y = out_tile.height / infer_h
                if scale_x is None:
                    scale_x, scale_y = current_scale_x, current_scale_y
                    if scale_x <= 0 or scale_y <= 0:
                        raise ValueError('Escala de saída inválida.')
                    out_w = int(round(width * scale_x))
                    out_h = int(round(height * scale_y))
                    output_canvas = Image.new('RGB', (out_w, out_h))
                    update_job(
                        job_id,
                        output_width=out_w,
                        output_height=out_h,
                        detected_scale=round((scale_x + scale_y) / 2, 3),
                    )
                elif abs(current_scale_x - scale_x) > 1e-6 or abs(current_scale_y - scale_y) > 1e-6:
                    raise RuntimeError('O modelo retornou escalas diferentes entre tiles.')

                # Descarta o contexto (overlap) e, no último tile, também a parte que foi
                # adicionada apenas para completar o múltiplo do core.
                crop_left = int(round(overlap * scale_x))
                crop_top = int(round(overlap * scale_y))
                crop_right = crop_left + int(round(actual_core_w * scale_x))
                crop_bottom = crop_top + int(round(actual_core_h * scale_y))
                core_out = out_tile.crop((crop_left, crop_top, crop_right, crop_bottom))

                paste_x = int(round(core_x * scale_x))
                paste_y = int(round(core_y * scale_y))
                output_canvas.paste(core_out, (paste_x, paste_y))

                done += 1
                progress = 5 + int(done / total * 90)
                elapsed = time.perf_counter() - started
                eta = (elapsed / done) * (total - done) if done else None
                update_job(
                    job_id,
                    progress=progress,
                    done_tiles=done,
                    message=f'Processando tile {done}/{total} • GPU {infer_w}×{infer_h}',
                    eta_seconds=round(eta, 1) if eta else 0,
                )

        ext = output_format.lower()
        if ext not in {'png', 'webp', 'jpg', 'jpeg'}:
            ext = 'png'
        suffix = '.jpg' if ext in {'jpg', 'jpeg'} else f'.{ext}'
        out_path = OUTPUT_DIR / f'{job_id}{suffix}'
        save_kwargs = {}
        if ext == 'png':
            save_kwargs['compress_level'] = 4
        else:
            save_kwargs['quality'] = max(1, min(int(quality), 100))
        output_canvas.save(
            out_path,
            format='JPEG' if ext in {'jpg', 'jpeg'} else ext.upper(),
            **save_kwargs,
        )

        elapsed = time.perf_counter() - started
        update_job(
            job_id,
            state='done',
            progress=100,
            message='Concluído',
            elapsed_seconds=round(elapsed, 2),
            eta_seconds=0,
            result_path=str(out_path),
            mime='image/jpeg' if ext in {'jpg', 'jpeg'} else f'image/{ext}',
        )
    except Exception as exc:
        error_text = str(exc)
        error_lower = error_text.lower()
        oom_like = any(k in error_lower for k in (
            'out of memory', 'e_outofmemory', 'resource exhausted',
            'failed to allocate', 'allocation failed', 'not enough memory',
        ))
        fallback = next((v for v in (512, 384, 256, 192, 128, 96, 64) if effective_core and v < effective_core), None)

        if oom_like and fallback is not None and not fixed:
            update_job(
                job_id,
                state='running',
                progress=1,
                message=f'VRAM insuficiente em tile {effective_core}; tentando {fallback}…',
                effective_tile=fallback,
            )
            gc.collect()
            process_tiled(job_id, input_path, model_filename, fallback, overlap, output_format, quality)
            return

        if '80070057' in error_lower or 'parâmetro incorreto' in error_lower or 'parameter is incorrect' in error_lower:
            error_text += (
                '\nDirectML retornou 0x80070057. Esta versão já usa tiles de shape fixa; '
                'se o erro persistir desde o primeiro tile, o modelo ONNX/exportação pode conter '
                'uma operação incompatível com o DmlExecutionProvider.'
            )
        update_job(job_id, state='error', progress=0, message='Falha no processamento', error=error_text)
    finally:
        try:
            os.unlink(input_path)
        except OSError:
            pass


@app.route('/')
def home():
    return send_from_directory('.', 'index.html')


@app.route('/api/status')
def status():
    return jsonify({
        'available_providers': AVAILABLE_PROVIDERS,
        'active_preference': PREFERRED_PROVIDERS,
        'directml': 'DmlExecutionProvider' in AVAILABLE_PROVIDERS,
        'models': len(list_available_models()),
    })


@app.route('/api/models')
def get_models():
    return jsonify(list_available_models())


@app.route('/api/models/<path:model_filename>')
def get_model_info(model_filename):
    try:
        return jsonify(model_info(model_filename))
    except Exception as exc:
        return jsonify({'error': str(exc)}), 400


@app.route('/api/upscale/start', methods=['POST'])
def start_upscale():
    if 'image' not in request.files:
        return jsonify({'error': 'Nenhuma imagem enviada.'}), 400
    try:
        model_filename = safe_model_name(request.form.get('model', ''))
        tile_size = int(request.form.get('tile_size', 256))
        overlap = int(request.form.get('overlap', 16))
        output_format = request.form.get('format', 'png')
        quality = int(request.form.get('quality', 95))
        upload = request.files['image']
        if not upload.filename:
            raise ValueError('Arquivo inválido.')

        fd, input_path = tempfile.mkstemp(prefix='upscale_', suffix=Path(upload.filename).suffix or '.img')
        os.close(fd)
        upload.save(input_path)

        # Validação rápida da imagem antes de enfileirar.
        with Image.open(input_path) as check:
            check.verify()

        job_id = uuid.uuid4().hex
        with jobs_lock:
            jobs[job_id] = {
                'id': job_id, 'state': 'queued', 'progress': 0, 'message': 'Na fila',
                'filename': upload.filename, 'model': model_filename, 'created_at': time.time()
            }
        executor.submit(process_tiled, job_id, input_path, model_filename, tile_size, overlap, output_format, quality)
        return jsonify({'job_id': job_id}), 202
    except Exception as exc:
        try:
            if 'input_path' in locals(): os.unlink(input_path)
        except OSError:
            pass
        return jsonify({'error': str(exc)}), 400


@app.route('/api/jobs/<job_id>')
def get_job(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify({'error': 'Job não encontrado.'}), 404
        public = {k: v for k, v in job.items() if k != 'result_path'}
    public['result_url'] = f'/api/jobs/{job_id}/result' if public.get('state') == 'done' else None
    return jsonify(public)


@app.route('/api/jobs/<job_id>/result')
def get_result(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job or job.get('state') != 'done' or not job.get('result_path'):
            return jsonify({'error': 'Resultado ainda não disponível.'}), 404
        path = job['result_path']
        mime = job.get('mime', 'image/png')
    return send_file(path, mimetype=mime, as_attachment=False)


# Compatibilidade com clientes da versão antiga: processa e aguarda o job.
@app.route('/api/upscale', methods=['POST'])
def legacy_upscale():
    return jsonify({'error': 'Endpoint atualizado. Use /api/upscale/start e acompanhe /api/jobs/<id>.'}), 410


if __name__ == '__main__':
    print('Providers:', ', '.join(AVAILABLE_PROVIDERS))
    print('Servidor rodando em http://localhost:5000')
    app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)
