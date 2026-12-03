# Portfolio-CV-MVP — модели

| Файл | Размер, байт | SHA-256 |
|---|---:|---|
| det_500m.onnx | 2524817 | `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a` |
| w600k_mbf.onnx | 13616099 | `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f` |
| minifasnetv2_2.7_80x80.onnx | 1743495 | `8ea5552624053fef892a77e7d40b7ade37e996a94efdcbab352179cb9c46ae73` |

SCRFD-500M и MobileFaceNet: семейство InsightFace buffalo_sc.
Источник: https://github.com/deepinsight/insightface/tree/master/model_zoo .
MobileFaceNet: выровненный BGR crop 112×112, далее RGB, (pixel−127.5)/127.5, 512-мерный embedding.
MiniFASNetV2: локальный ONNX-экспорт Minivision 2.7_80x80_MiniFASNetV2.pth,
BGR 80×80, crop ×2.7 с minivision_shift, значения пикселей без /255,
три логита, bona_fide — класс 1. Источник: https://github.com/minivision-ai/Silent-Face-Anti-Spoofing .
Точная версия экспортёра и исходный hash PTH в этой поставке не установлены; не выдаём их за подтверждённые.

Настройки берутся из неизменённых configs и build_local_service:
matching 0.27 / 0.32, PAD 0.10, blur 40, minimum face edge 64 px,
detector confidence 0.6, candidate_frames 16, frames_for_analysis 5.
Лимиты загрузки: фото 10 MB, видео 100 MB, длительность до 240 s.
Профили и их SHA-256 сохранены в BASELINE_PROVENANCE.json.

Это кадровая RGB PAD, не полноценная обученная видеомодель. Не гарантируется обнаружение replay,
масок, deepfake, инъекций видеопотока и атак вне распределения обучения.
Не переносите показатели поздней R50/BASOV/SBI-сборки на этот MVP.
