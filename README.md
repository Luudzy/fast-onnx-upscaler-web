## 💡 Créditos e Agradecimentos

Este projeto utiliza e integra diversas ferramentas e implementações de código aberto da comunidade de IA e visão computacional:

* **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** — Desenvolvido por *Xintao Wang, Liangbin Xie, Chao Dong e Ying Shan*. Responsável pela arquitetura fundamental e pelos pesos originais dos modelos ESRGAN/RealESRGAN.
* **[realesrgan-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN/releases)** — Binário/port standalone otimizado para o framework **[NCNN](https://github.com/Tencent/ncnn)** (desenvolvido pela *Tencent*), viabilizando inferência acelerada via Vulkan sem dependências pesadas de ambiente.
* **[ONNX Runtime](https://github.com/microsoft/onnxruntime)** — Mantido pela *Microsoft*, utilizado com o provedor **DirectML Execution Provider** para habilitar aceleração por hardware nativa via DirectX 12 em GPUs integradas/dedicadas (AMD Radeon, Intel e Nvidia).
* **Comunidade [OpenModelDB](https://openmodeldb.info/) / Hugging Face** — Pela conversão de modelos, fine-tunes e disponibilização de pesos da comunidade nos formatos `.onnx`, `.bin/.param` e `.pth` (como *AnimeSharp*, *Nomos8k*, etc.).

---

## 💡 Credits & Acknowledgments

This project relies on and integrates several open-source tools and implementations from the AI and computer vision community:

* **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** — Developed by *Xintao Wang, Liangbin Xie, Chao Dong, and Ying Shan*. Authors of the foundational architecture and original ESRGAN/RealESRGAN model weights.
* **[realesrgan-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN/releases)** — Standalone port/executable optimized for the **[NCNN](https://github.com/Tencent/ncnn)** framework (developed by *Tencent*), enabling high-performance Vulkan GPU acceleration with zero build dependencies.
* **[ONNX Runtime](https://github.com/microsoft/onnxruntime)** — Maintained by *Microsoft*, leveraging the **DirectML Execution Provider** for native DirectX 12 hardware acceleration across AMD Radeon (integrated/discrete), Intel, and Nvidia GPUs.
* **[OpenModelDB](https://openmodeldb.info/) / Hugging Face Community** — For community-driven model conversions, fine-tunes, and weight distributions across `.onnx`, `.bin/.param`, and `.pth` formats (such as *AnimeSharp*, *Nomos8k*, etc.).
