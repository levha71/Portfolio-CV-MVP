import { useEffect, useRef, useState } from 'react';
import { ArrowRight, RotateCcw } from 'lucide-react';
import { OperatorShell } from '@/components/operator-shell';
import { UploadCard } from '@/components/upload-card';
import { ResultPanel } from '@/components/result-panel';
import { inspectLocalMedia } from '@/lib/media-inspection';
import { issueText, reasonText, stages } from '@/lib/presentation';
import { checkPair, inspectReference, type ReferenceAssessment, type VerificationConfig, type VerificationResult } from '@/lib/verification-api';
import type { ValidationIssue } from '@/lib/readiness';

type Selection = { file: File | null; url: string | null; issues: ValidationIssue[]; checking: boolean; assessment: ReferenceAssessment | null };
const empty = (): Selection => ({ file: null, url: null, issues: [], checking: false, assessment: null });

export function VerificationPage({ config, configError, reloadConfig }: { config: VerificationConfig | null; configError: string | null; reloadConfig: () => void }) {
  const [photo, setPhoto] = useState<Selection>(empty);
  const [video, setVideo] = useState<Selection>(empty);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [stage, setStage] = useState(0);
  const [result, setResult] = useState<VerificationResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const photoRef = useRef<Selection>(photo); const videoRef = useRef<Selection>(video);
  const photoRequest = useRef<AbortController | null>(null);
  const checkRequest = useRef<AbortController | null>(null);
  const sequence = useRef({ photo: 0, video: 0 });
  useEffect(() => { photoRef.current = photo; }, [photo]);
  useEffect(() => { videoRef.current = video; }, [video]);
  useEffect(() => () => {
    photoRequest.current?.abort(); checkRequest.current?.abort();
    if (photoRef.current.url) URL.revokeObjectURL(photoRef.current.url);
    if (videoRef.current.url) URL.revokeObjectURL(videoRef.current.url);
  }, []);

  async function select(kind: 'photo' | 'video', file: File | null) {
    const current = kind === 'photo' ? photoRef.current : videoRef.current;
    if (current.url) URL.revokeObjectURL(current.url);
    if (kind === 'photo') photoRequest.current?.abort();
    const ticket = ++sequence.current[kind];
    const next: Selection = file ? { file, url: URL.createObjectURL(file), issues: [], checking: true, assessment: null } : empty();
    if (kind === 'photo') { photoRef.current = next; setPhoto(next); } else { videoRef.current = next; setVideo(next); }
    setResult(null); setError(null);
    if (!file) return;
    let issues: ValidationIssue[];
    try { issues = (await inspectLocalMedia(file, kind === 'photo' ? 'portrait' : 'video')).issues; }
    catch { issues = [{ code: 'UNSUPPORTED_MEDIA' }]; }
    if (ticket !== sequence.current[kind]) return;
    const needsReferenceCheck = kind === 'photo' && issues.length === 0 && !!config?.model_directory_set;
    const inspected = { ...next, issues, checking: needsReferenceCheck };
    if (kind === 'photo') { photoRef.current = inspected; setPhoto(inspected); }
    else { videoRef.current = inspected; setVideo(inspected); }
    if (needsReferenceCheck) {
      const controller = new AbortController(); photoRequest.current = controller;
      try {
        const assessment = await inspectReference(file, controller.signal);
        if (ticket === sequence.current.photo) setPhoto(previous => ({ ...previous, assessment, checking: false }));
      } catch (cause) {
        if (!controller.signal.aborted && ticket === sequence.current.photo) {
          setPhoto(previous => ({ ...previous, checking: false }));
          setError(cause instanceof Error ? cause.message : 'Не удалось проверить фото.');
        }
      }
    }
  }

  const photoWarning = photo.assessment?.state === 'warning' ? (reasonText[photo.assessment.reason_code ?? ''] ?? 'Фото требует проверки.') : null;
  const ready = !!photo.file && !!video.file && !photo.checking && !video.checking && !photo.issues.length && !video.issues.length && photo.assessment?.state === 'face_found' && !!config?.model_directory_set && confirmed && !busy;
  async function run() {
    if (!ready || !photo.file || !video.file) return;
    setResult(null); setError(null); setBusy(true); setStage(0);
    const controller = new AbortController(); checkRequest.current = controller;
    const started = Date.now();
    const ticker = window.setInterval(() => setStage(Math.min(4, Math.floor((Date.now() - started) / 2200))), 300);
    try { const answer = await checkPair(photo.file, video.file, controller.signal); setStage(5); setResult(answer); }
    catch (cause) { if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : 'Проверка не завершилась.'); }
    finally { window.clearInterval(ticker); setBusy(false); }
  }

  return <OperatorShell current="check" config={config}>
    <main className="page-wrap">
      <div className="page-intro"><div><span className="eyebrow">РАБОЧЕЕ МЕСТО ОПЕРАТОРА</span><h1>Проверка личности по лицу</h1><p>Сопоставьте эталонное фото с видео. Сходство и проверка живости отображаются отдельно.</p></div><span className="intro-mark">1:1<br/>VERIFY</span></div>
      {configError && <div className="banner warning" role="alert">{configError} <button type="button" onClick={reloadConfig}>Повторить подключение</button></div>}
      {config && !config.model_directory_set && <div className="banner warning" role="status">Локальные веса моделей не подключены. Проверьте папку models проекта Portfolio-CV-MVP.</div>}
      <div className="upload-grid">
        <UploadCard kind="photo" file={photo.file} url={photo.url} issues={photo.issues} busy={busy} assessment={photoWarning} onSelect={file => { void select('photo', file); }} />
        <UploadCard kind="video" file={video.file} url={video.url} issues={video.issues} busy={busy} onSelect={file => { void select('video', file); }} />
      </div>
      <div className="action-card">
        <div><h2>Готово к проверке?</h2><p>Фото и видео будут обработаны локально. В Git и внешние сервисы файлы не передаются.</p>
          <label className="consent-line"><input type="checkbox" checked={confirmed} onChange={event => setConfirmed(event.target.checked)} disabled={busy} /> Подтверждаю право локально обработать выбранные материалы</label></div>
        <button className="primary-button" type="button" disabled={!ready} onClick={() => void run()}>Проверить <ArrowRight size={19} /></button>
      </div>
      {photo.checking && <p className="quiet-status" role="status">Проверяем формат и наличие лица на фото…</p>}
      {error && <div className="banner warning" role="alert">{error} <button type="button" onClick={() => { setError(null); reloadConfig(); }}><RotateCcw size={15} /> Повторить</button></div>}
      {busy && <section className="progress-card" role="status"><div className="progress-head"><h2>Обрабатываем материалы</h2><span>Этап {stage + 1} из {stages.length}</span></div><div className="progress-track"><span style={{ width: `${((stage + 1) / stages.length) * 100}%` }} /></div><ol>{stages.map((item, index) => <li key={item} className={index === stage ? 'current' : index < stage ? 'done' : ''}>{item}</li>)}</ol><p>Этапы показывают ориентир по времени; backend возвращает результат после завершения обработки.</p></section>}
      {result && <ResultPanel result={result} />}
      {!busy && !result && <div className="empty-result"><span>РЕЗУЛЬТАТ ПОЯВИТСЯ ЗДЕСЬ</span><p>Выберите эталонное фото и видео, затем нажмите «Проверить».</p></div>}
      {photo.issues.length > 0 && <span className="sr-only">{photo.issues.map(issue => issueText[issue.code]).join(' ')}</span>}
    </main>
  </OperatorShell>;
}
