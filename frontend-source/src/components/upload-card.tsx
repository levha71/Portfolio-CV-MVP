import { ImagePlus, Video, X } from 'lucide-react';
import { formatBytes, issueText } from '@/lib/presentation';
import type { ValidationIssue } from '@/lib/readiness';

export function UploadCard({ kind, file, url, issues, busy, assessment, onSelect }: {
  kind: 'photo' | 'video'; file: File | null; url: string | null;
  issues: ValidationIssue[]; busy: boolean; assessment?: string | null;
  onSelect: (file: File | null) => void;
}) {
  const photo = kind === 'photo';
  return <section className="upload-card" aria-label={photo ? 'Эталонное фото' : 'Видео проверки'}>
    <div className="card-heading"><span className="step-number">{photo ? '01' : '02'}</span>
      <div><h2>{photo ? 'Эталонное фото' : 'Видео проверки'}</h2>
        <p>{photo ? 'Чёткий снимок с одним лицом' : 'Запись человека для сравнения и PAD'}</p></div>
    </div>
    <label className={`dropzone ${url ? 'has-media' : ''}`}>
      {url ? (photo ? <img src={url} alt="Выбранное эталонное фото" /> :
        <video src={url} controls preload="metadata" aria-label="Предпросмотр видео проверки" />) :
        <div className="dropzone-empty">{photo ? <ImagePlus size={36} /> : <Video size={36} />}
          <strong>{photo ? 'Выберите фото' : 'Выберите видео'}</strong>
          <span>{photo ? 'JPEG или PNG · до 10 МБ' : 'MP4 · до 100 МБ · до 4 минут'}</span></div>}
      <input type="file" accept={photo ? 'image/jpeg,image/png' : 'video/mp4'}
        disabled={busy} onChange={event => { onSelect(event.target.files?.[0] ?? null); event.target.value = ''; }} />
    </label>
    {file && <div className="file-line"><div className="file-name"><strong title={file.name}>{file.name}</strong><span>{formatBytes(file.size)}</span></div>
      <button type="button" className="icon-button" aria-label="Убрать файл" disabled={busy} onClick={() => onSelect(null)}><X size={18} /></button></div>}
    {issues.length > 0 && <div className="inline-warning" role="alert">{issues.map((issue, i) => <p key={`${issue.code}-${i}`}>{issueText[issue.code]}</p>)}</div>}
    {assessment && <div className="inline-warning" role="status">{assessment}</div>}
    {!file && <p className="card-hint">Файл остаётся на этом устройстве и передаётся только локальному backend при проверке.</p>}
  </section>;
}
