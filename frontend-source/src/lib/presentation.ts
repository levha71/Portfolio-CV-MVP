import type { VerificationStatus, PadState } from './verification-api';
import type { ValidationIssueCode } from './readiness';

export const stages = [
  'Анализ видео', 'Поиск лица', 'Проверка качества',
  'Сравнение лица', 'Проверка живости', 'Формирование результата',
] as const;

export const statusText: Record<VerificationStatus, string> = {
  verified: 'Личность подтверждена',
  manual_review: 'Требуется ручная проверка',
  not_verified: 'Личность не подтверждена',
  not_evaluable: 'Проверка невозможна',
};

export const reasonText: Record<string, string> = {
  reference_unavailable: 'Эталонное фото недоступно.',
  reference_image_invalid: 'Эталонное фото не удалось прочитать.',
  reference_no_face: 'На эталонном фото лицо не найдено.',
  reference_multiple_faces: 'На эталонном фото обнаружено несколько лиц.',
  reference_geometry_invalid: 'Лицо на фото не удалось надёжно измерить.',
  reference_quality_low: 'Качество эталонного фото недостаточно.',
  media_invalid: 'Видео не удалось прочитать или оно превышает лимиты.',
  video_unavailable: 'Видео недоступно.',
  video_evidence_invalid: 'Данные выбранных кадров некорректны.',
  insufficient_good_frames: 'Недостаточно пригодных кадров для сравнения.',
  insufficient_frames: 'Недостаточно кадров для сравнения.',
  matching_unavailable: 'Сравнение лица недоступно.',
  matching_evidence_invalid: 'Результат сравнения некорректен.',
  face_geometry_invalid: 'Не удалось надёжно измерить лицо в видео.',
  matching_uncalibrated: 'Порог сходства ещё не откалиброван.',
  match_below_pilot_reject: 'Сходство ниже пробной границы matching.',
  match_borderline: 'Сходство в пробной зоне ручной проверки.',
  match_above_pilot_accept: 'Сходство выше пробной границы matching.',
  pad_passed_mvp: 'PAD пройден по временному порогу локального MVP.',
  pad_possible_spoof: 'PAD обнаружил признаки возможной подмены; нужна ручная проверка.',
  matching_low: 'Сходство ниже нижней границы.',
  matching_borderline: 'Сходство в зоне ручной проверки.',
  matching_high: 'Сходство выше верхней границы.',
  pad_unavailable: 'Проверка живости недоступна.',
  pad_uncalibrated: 'Порог проверки живости ещё не откалиброван.',
  pad_insufficient_frames: 'Недостаточно кадров для проверки живости.',
  pad_invalid_output: 'Ответ PAD-модели некорректен.',
  pad_evidence_invalid: 'Результат PAD некорректен.',
  pad_input_invalid: 'Входные кадры для PAD некорректны.',
  pad_multiple_faces: 'В видео обнаружено несколько лиц. PAD не может дать однозначный результат.',
  detector_unavailable: 'Поиск лица временно недоступен.',
  encoder_unavailable: 'Модель сравнения временно недоступна.',
  embedding_invalid: 'Не удалось получить корректное представление лица.',
  pipeline_unavailable: 'Локальный pipeline временно недоступен.',
  pad_config_incompatible: 'Конфигурация PAD несовместима с видео.',
  routing_config_invalid: 'Настройки решения некорректны.',
};

export const issueText: Record<ValidationIssueCode, string> = {
  EMPTY_FILE: 'Файл пустой.',
  FILE_TOO_LARGE: 'Файл превышает допустимый размер.',
  UNSUPPORTED_MEDIA: 'Формат файла не поддерживается.',
  INVALID_DIMENSIONS: 'Не удалось прочитать размеры изображения или видео.',
  IMAGE_TOO_LARGE_TO_DECODE: 'Изображение слишком велико для локальной обработки.',
  INVALID_DURATION: 'Не удалось определить длительность видео.',
  VIDEO_TOO_LONG: 'Видео длится более 4 минут.',
};

export function padText(state: PadState): string {
  if (state === 'no_spoof_indicators') return 'Признаков подмены не обнаружено';
  if (state === 'possible_spoof') return 'Возможна подмена / replay';
  if (state === 'uncalibrated') return 'PAD не откалиброван';
  if (state === 'ambiguous_faces') return 'На кадрах несколько лиц — PAD не может оценить запись';
  return 'Недостаточно данных для проверки живости';
}

export function formatBytes(bytes: number): string {
  return bytes < 1_000_000 ? `${Math.round(bytes / 1000)} КБ` : `${(bytes / 1_000_000).toFixed(1)} МБ`;
}

export function formatTime(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}
