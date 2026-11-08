СЕМИНАР 1. TENSORRT И OPENVINO

Откройте seminar_1.pdf. Редактируемая версия задания — seminar_1.docx.
Скрипты находятся в scripts, шаблоны отчёта — в results.
Все команды выполняются из каталога seminar_1.

ПОДГОТОВКА

Нужны Python 3.12, Linux, Docker и доступ к NVIDIA GPU с драйвером,
совместимым с образом Triton 26.09. Для CPU-части используется OpenVINO.
Загрузку данных и установку зависимостей выполните до занятия.
На общем стенде используйте предоставленное окружение.

1. Создайте CPU-окружение и подготовьте данные:

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python scripts/prepare.py --download
python scripts/build_ov.py --int8
python scripts/environment.py
mv results/environment.json results/cpu-environment.json
python -m pip freeze > results/cpu-freeze.txt

Если Imagenette уже загружен, вместо --download передайте:
python scripts/prepare.py --root /path/to/imagenette2-160

Скрипт загружает веса ResNet-18, готовит 300 калибровочных изображений
из train и 500 проверочных из val, сохраняет эталонные ответы и два ONNX.
Предобработка соответствует ResNet18_Weights.IMAGENET1K_V1.
Созданные файлы находятся в artifacts.

2. Соберите GPU-окружение и запустите контейнер:

docker build -t hse-inference-lab:26.09 .
docker run --rm -it --gpus all -v "$PWD:/lab" hse-inference-lab:26.09 bash

Внутри контейнера выполните:

python3 scripts/build_trt.py --onnx artifacts/resnet18.onnx --out artifacts/resnet18.plan
python3 scripts/build_trt.py --onnx artifacts/resnet18_fp16.onnx --out artifacts/resnet18_fp16.plan
python3 scripts/environment.py
mv results/environment.json results/gpu-environment.json
python3 -m pip freeze > results/gpu-freeze.txt

Измерения TensorRT выполняйте в этом контейнере, OpenVINO — в CPU-окружении.
Для сопоставимых измерений не запускайте другие задачи на том же устройстве.

РЕЗУЛЬТАТЫ

Следуйте заданиям seminar_1.pdf. Сохраните отчёты JSON, заполните
results/optimization.csv и results/conclusion.txt.
Сохраните artifacts: выбранный engine, проверочные данные и эталонные
ответы понадобятся во втором семинаре. Engine собирайте на той GPU,
на которой затем будете запускать сервер.

Документация:
https://docs.nvidia.com/deeplearning/tensorrt/latest/
https://docs.openvino.ai/2026/
https://github.com/fastai/imagenette
