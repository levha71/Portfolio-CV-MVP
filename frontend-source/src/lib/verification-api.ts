/** Same-origin client for the local FastAPI operator contract. */

export type VerificationStatus = 'verified' | 'manual_review' | 'not_verified' | 'not_evaluable';
export type PadState = 'no_spoof_indicators' | 'possible_spoof' | 'uncalibrated' | 'insufficient_data' | 'ambiguous_faces';

export type VerificationConfig = {
  model_directory_set: boolean;
  photo_max_bytes: number;
  video_max_bytes: number;
  video_max_duration_seconds: number;
  video_max_frame_pixels: number;
  frames_for_analysis: number;
  candidate_frames: number;
  min_face_edge_px: number | null;
  min_detection_confidence: number | null;
  min_blur_variance: number;
  matching_accept_at_or_above: number | null;
  matching_reject_below: number | null;
  pad_bona_fide_at_or_above: number | null;
  thresholds_revision: number;
  thresholds_effective: boolean;
  matching_pilot_effective: boolean;
};

export type ReferenceAssessment = {
  state: 'face_found' | 'warning';
  reason_code: string | null;
  quality_calibrated: boolean;
};

export type SelectedFrame = {
  index: number;
  timestamp_seconds: number;
  image_data_url: string;
};

export type VerificationResult = {
  status: VerificationStatus;
  reason_codes: string[];
  matching_score: number | null;
  matching_calibrated: boolean;
  matching_pilot_active: boolean;
  matching_band: 'low' | 'borderline' | 'high' | null;
  pad_state: PadState;
  pad_calibrated: boolean;
  pad_pilot_active: boolean;
  quality_state: 'sufficient' | 'insufficient';
  analyzed_frame_count: number;
  eligible_frame_count: number;
  quality_rejected_count: number;
  no_face_frame_count: number;
  multiple_faces_frame_count: number;
  first_multiple_faces_timestamp_seconds: number | null;
  invalid_geometry_frame_count: number;
  face_too_small_count: number;
  low_detector_confidence_count: number;
  low_sharpness_count: number;
  selected_frame_count: number;
  selected_frames: SelectedFrame[];
};

export type EditableSettings = {
  matching_reject_below: number | null;
  matching_accept_at_or_above: number | null;
  pad_bona_fide_at_or_above: number | null;
  min_blur_variance: number;
  min_face_edge_px: number;
  min_detection_confidence: number;
  frames_for_analysis: number;
  candidate_frames: number;
};

export type DraftDecisionSettings = EditableSettings & {
  profile_id: string;
  version: string;
  revision: number;
  status: string;
  effective: boolean;
  is_default: boolean;
  default_values: EditableSettings;
};

async function parseResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const status = response.status;
    if (status === 503) throw new Error('Локальный backend или модели пока недоступны.');
    if (status === 413) throw new Error('Файл превышает допустимый размер.');
    if (status === 415) throw new Error('Неподдерживаемый формат файла.');
    if (status === 422) throw new Error('Файл не удалось прочитать.');
    throw new Error('Проверка не завершилась. Повторите после проверки локального backend.');
  }
  return response.json() as Promise<T>;
}

export async function loadVerificationConfig(signal?: AbortSignal): Promise<VerificationConfig> {
  return parseResponse<VerificationConfig>(await fetch('/api/v1/verification/config', {
    cache: 'no-store', signal,
  }));
}

export async function loadDraftDecisionSettings(signal?: AbortSignal): Promise<DraftDecisionSettings | null> {
  const response = await fetch('/api/v1/decision-settings', { cache: 'no-store', signal });
  if (response.status === 503 || response.status === 403) return null;
  return parseResponse<DraftDecisionSettings>(response);
}

export async function saveDraftDecisionSettings(
  current: DraftDecisionSettings, values: EditableSettings,
): Promise<DraftDecisionSettings> {
  return parseResponse<DraftDecisionSettings>(await fetch('/api/v1/decision-settings', {
    method: 'PUT', cache: 'no-store',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      profile_id: current.profile_id, version: current.version,
      ...values,
      expected_revision: current.revision,
    }),
  }));
}

export async function restoreDraftDecisionSettings(current: DraftDecisionSettings): Promise<DraftDecisionSettings> {
  return parseResponse<DraftDecisionSettings>(await fetch('/api/v1/decision-settings/restore-defaults', {
    method: 'POST', cache: 'no-store', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ expected_revision: current.revision }),
  }));
}

export async function inspectReference(file: File, signal?: AbortSignal): Promise<ReferenceAssessment> {
  return parseResponse<ReferenceAssessment>(await fetch('/api/v1/verification/reference-check', {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: file,
    cache: 'no-store',
    signal,
  }));
}

export async function checkPair(photo: File, video: File, signal?: AbortSignal): Promise<VerificationResult> {
  const body = new Blob([photo, video], { type: 'application/octet-stream' });
  return parseResponse<VerificationResult>(await fetch('/api/v1/verification/check', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/octet-stream',
      'X-Photo-Bytes': String(photo.size),
      'X-Video-Bytes': String(video.size),
    },
    body,
    cache: 'no-store',
    signal,
  }));
}
