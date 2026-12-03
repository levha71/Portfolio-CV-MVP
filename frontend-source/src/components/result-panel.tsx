import { AlertTriangle, CheckCircle2, CircleHelp, ScanFace, ShieldCheck } from 'lucide-react';
import { formatTime, padText, reasonText, statusText } from '@/lib/presentation';
import type { VerificationResult } from '@/lib/verification-api';

export function ResultPanel({ result }: { result: VerificationResult }) {
  const spoof = result.pad_state === 'possible_spoof';
  const band = result.matching_band;
  return <section className="results" aria-live="polite">
    <div className={`decision-card status-${result.status}`}>
      <span className="eyebrow">ИТОГ ПРОВЕРКИ</span>
      <div className="decision-main">{spoof ? <AlertTriangle size={34} /> : result.status === 'verified' ? <CheckCircle2 size={34} /> : <CircleHelp size={34} />}
        <h2>{statusText[result.status]}</h2></div>
      {spoof && <p className="spoof-alert">Обнаружены признаки возможной подмены или replay.</p>}
      {result.status === 'not_evaluable' && !spoof && <p>{result.pad_state === 'ambiguous_faces'
        ? 'На части кадров обнаружено несколько лиц. Для автоматической проверки нужна запись с одним человеком.'
        : 'Автоматическое решение недоступно. Проверьте причины ниже.'}</p>}
    </div>
    <div className="result-grid">
      <article className="info-card"><div className="section-title"><ScanFace size={21} /><h3>Сходство лица</h3></div>
        <div className="score">{result.matching_score === null ? 'Нет оценки' : result.matching_score.toFixed(3)}</div>
        <p className="muted">Косинусное сходство модели. Это не вероятность личности.</p>
        {band && <p className="matching-band" role="status">{band === 'high' ? 'Matching пройден по пробному порогу' : band === 'low' ? 'Matching ниже пробной границы' : 'Matching требует ручной проверки'}</p>}
        <div className="score-scale" aria-label={band ? `Пробный диапазон сходства: ${band === 'low' ? 'низкое' : band === 'high' ? 'высокое' : 'пограничное'}` : 'Шкала сходства: диапазон не определён'}>
          <span className={band === 'low' ? 'is-active' : ''}/><span className={band === 'borderline' ? 'is-active' : ''}/><span className={band === 'high' ? 'is-active' : ''}/>
        </div>
        <div className="scale-labels"><span>Низкое</span><span>Пограничное</span><span>Высокое</span></div>
        <p className="calibration-note">{result.matching_pilot_active
          ? 'Действуют пробные границы matching для локального MVP. Независимая оценка ещё не проведена.'
          : result.matching_calibrated ? 'Порог активен в backend.' : 'Диапазоны не откалиброваны; положение оценки на шкале не определяется.'}</p>
      </article>
      <article className="info-card"><div className="section-title"><ShieldCheck size={21} /><h3>Liveness / PAD</h3></div>
        <div className={`pad-state ${spoof ? 'danger' : ''}`}>{padText(result.pad_state)}</div>
        {result.pad_state === 'ambiguous_faces' && result.first_multiple_faces_timestamp_seconds !== null &&
          <p className="calibration-note">Проверьте видео около {formatTime(result.first_multiple_faces_timestamp_seconds)}: детектор увидел ещё одно лицо или похожую на лицо область. Это может быть человек на фоне или ложная находка.</p>}
        <p className="muted">Проверка живости рассматривается отдельно от сходства лица.</p>
        {!result.pad_calibrated && <p className="calibration-note">{result.pad_pilot_active ? 'Действует временный порог локального MVP. Spoof/replay выборка не проверена.' : 'Порог PAD не задан.'}</p>}
      </article>
    </div>
    <article className="info-card"><div className="section-title"><ScanFace size={21} /><h3>Качество входных данных</h3></div>
      <p className="pad-state">{result.quality_state === 'sufficient' ? 'Кадров для сравнения достаточно' : 'Недостаточно пригодных кадров'}</p>
      <p className="muted">Проанализировано: {result.analyzed_frame_count}. Пригодных: {result.eligible_frame_count}. Использовано для сравнения: {result.selected_frame_count}. Отклонено по качеству: {result.quality_rejected_count}.</p>
      <p className="muted">Лицо не найдено: {result.no_face_frame_count}. Несколько лиц: {result.multiple_faces_frame_count}. Лицо не удалось измерить: {result.invalid_geometry_frame_count}.</p>
      {result.quality_state === 'insufficient' && <p className="calibration-note">Если кадров недостаточно, система не может оценить сходство и не делает вывод, что это другой человек. Попробуйте видео, где лицо крупнее и чётче.</p>}
      {result.quality_rejected_count > 0 && <p className="muted">Причины отбраковки: лицо слишком маленькое — {result.face_too_small_count}; низкая уверенность детектора — {result.low_detector_confidence_count}; низкая резкость — {result.low_sharpness_count}. Один кадр может иметь несколько причин.</p>}
    </article>
    <div className="result-grid">
      <article className="info-card"><h3>Причины решения</h3><ul className="reasons">{result.reason_codes.length ? result.reason_codes.map((code, index) => <li key={`${code}-${index}`}>{reasonText[code] ?? `Сигнал backend: ${code}`}</li>) : <li>Причины не предоставлены.</li>}
        {result.selected_frame_count > 0 && <li>Выбрано {result.selected_frame_count} пригодных кадров.</li>}</ul></article>
      <article className="info-card"><h3>Лучшие кадры</h3><p className="muted">Кадры, которые pipeline выбрал для сравнения.</p>
        {result.selected_frames.length ? <div className="frame-grid">{result.selected_frames.map(frame => <figure key={frame.index}>
          <img src={frame.image_data_url} alt={`Выбранный кадр ${frame.index + 1}`} /><figcaption>Кадр {frame.index + 1} · {frame.timestamp_seconds.toFixed(1)} с</figcaption></figure>)}</div> : <p className="empty-state">Пригодные кадры не выбраны.</p>}
      </article>
    </div>
  </section>;
}
