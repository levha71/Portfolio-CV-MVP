import { useEffect, useState } from 'react';
import { Settings2, ShieldCheck } from 'lucide-react';
import { OperatorShell } from '@/components/operator-shell';
import { loadDraftDecisionSettings, restoreDraftDecisionSettings, saveDraftDecisionSettings, type DraftDecisionSettings, type EditableSettings, type VerificationConfig } from '@/lib/verification-api';

const keys: (keyof EditableSettings)[] = ['matching_reject_below', 'matching_accept_at_or_above', 'pad_bona_fide_at_or_above', 'min_blur_variance', 'min_face_edge_px', 'min_detection_confidence', 'frames_for_analysis', 'candidate_frames'];
function valuesOf(source: EditableSettings): EditableSettings { return Object.fromEntries(keys.map(key => [key, source[key]])) as EditableSettings; }

function SettingField({ label, value, min, max, step, onChange, disabled }: { label: string; value: number | null; min: number; max: number; step: number; onChange: (value: number) => void; disabled: boolean }) {
  return <div className="setting-editor-row"><label>{label}<div className="threshold-controls">
    <input type="range" min={min} max={max} step={step} value={value ?? min} onChange={event => onChange(Number(event.target.value))} disabled={disabled} />
    <input type="number" min={min} max={max} step={step} value={value ?? ''} onChange={event => onChange(Number(event.target.value))} disabled={disabled} aria-label={label} />
  </div></label></div>;
}

export function SettingsPage({ config, configError, reloadConfig }: { config: VerificationConfig | null; configError: string | null; reloadConfig: () => void }) {
  const [draft, setDraft] = useState<DraftDecisionSettings | null>(null);
  const [values, setValues] = useState<EditableSettings | null>(null);
  const [restricted, setRestricted] = useState(false);
  const [outdatedBackend, setOutdatedBackend] = useState(false);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  useEffect(() => { const controller = new AbortController(); void loadDraftDecisionSettings(controller.signal).then(value => {
    if (value && !value.default_values) { setOutdatedBackend(true); return; }
    setDraft(value); setValues(value ? valuesOf(value) : null); setRestricted(value === null);
  }).catch(() => setRestricted(true)); return () => controller.abort(); }, []);
  function set<K extends keyof EditableSettings>(key: K, value: EditableSettings[K]) { setValues(current => current ? { ...current, [key]: value } : current); }
  const valid = values !== null && values.matching_reject_below !== null && values.matching_accept_at_or_above !== null && values.pad_bona_fide_at_or_above !== null
    && values.matching_reject_below >= -1 && values.matching_accept_at_or_above <= 1 && values.matching_reject_below < values.matching_accept_at_or_above
    && values.pad_bona_fide_at_or_above >= 0 && values.pad_bona_fide_at_or_above <= 1 && values.min_blur_variance >= 0 && values.min_blur_variance <= 5000
    && Number.isInteger(values.min_face_edge_px) && values.min_face_edge_px >= 16 && values.min_face_edge_px <= 512
    && values.min_detection_confidence >= 0 && values.min_detection_confidence <= 1
    && Number.isInteger(values.frames_for_analysis) && values.frames_for_analysis >= 5 && values.frames_for_analysis <= 8
    && Number.isInteger(values.candidate_frames) && values.candidate_frames >= values.frames_for_analysis && values.candidate_frames <= 100;
  const changed = Boolean(draft && values && keys.some(key => values[key] !== draft[key]));
  const defaultProfile = Boolean(draft && values && keys.every(key => values[key] === draft.default_values[key]));
  async function save() { if (!draft || !values || !valid || !changed || saving) return; setSaving(true); setMessage(null); try {
    const updated = await saveDraftDecisionSettings(draft, values); setDraft(updated); setValues(valuesOf(updated)); reloadConfig(); setMessage('Настройки сохранены и применяются к следующим проверкам.');
  } catch { setMessage('Не удалось сохранить настройки. Обновите страницу и повторите.'); } finally { setSaving(false); } }
  async function restore() { if (!draft || saving) return; setSaving(true); setMessage(null); try {
    const updated = draft.is_default ? draft : await restoreDraftDecisionSettings(draft);
    setDraft(updated); setValues(valuesOf(updated)); reloadConfig(); setMessage('Дефолтные значения MVP восстановлены.');
  } catch { setMessage('Не удалось восстановить настройки. Обновите страницу и повторите.'); } finally { setSaving(false); } }
  return <OperatorShell current="settings" config={config}><main className="page-wrap settings-page">
    <div className="page-intro"><div><span className="eyebrow">КОНФИГУРАЦИЯ</span><h1>Настройки верификации</h1><p>Пробный профиль локального MVP. Его значения не являются production-порогами.</p></div><Settings2 className="settings-symbol" size={52} strokeWidth={1.2} /></div>
    {configError && <div className="banner warning">{configError} <button type="button" onClick={reloadConfig}>Повторить подключение</button></div>}
    {draft && values ? <><div className="settings-grid">
      <section className="info-card settings-card"><div className="section-title"><h2>Решение и matching</h2><span className="tag">{defaultProfile ? 'Дефолтный MVP-профиль' : 'Изменён пользователем'}</span></div><div className="threshold-editor">
        <SettingField label="Нижняя граница matching" value={values.matching_reject_below} min={-1} max={1} step={0.01} disabled={saving} onChange={value => set('matching_reject_below', value)} />
        <SettingField label="Граница подтверждения matching" value={values.matching_accept_at_or_above} min={-1} max={1} step={0.01} disabled={saving} onChange={value => set('matching_accept_at_or_above', value)} />
        <SettingField label="PAD: минимальная оценка bona fide" value={values.pad_bona_fide_at_or_above} min={0} max={1} step={0.01} disabled={saving} onChange={value => set('pad_bona_fide_at_or_above', value)} />
        <p className="setting-note">Ниже нижней границы — не подтверждено; между границами — ручная проверка. Высокое сходство даёт подтверждение только при достаточном качестве и пройденном PAD.</p>
      </div></section>
      <section className="info-card settings-card"><div className="section-title"><h2>Качество и кадры</h2><span className="tag">{defaultProfile ? 'Дефолтный MVP-профиль' : 'Изменён пользователем'}</span></div><div className="threshold-editor">
        <SettingField label="Минимальное качество лица (резкость)" value={values.min_blur_variance} min={0} max={5000} step={1} disabled={saving} onChange={value => set('min_blur_variance', value)} />
        <SettingField label="Минимальный размер лица, px" value={values.min_face_edge_px} min={16} max={512} step={1} disabled={saving} onChange={value => set('min_face_edge_px', value)} />
        <SettingField label="Минимальная уверенность детектора" value={values.min_detection_confidence} min={0} max={1} step={0.01} disabled={saving} onChange={value => set('min_detection_confidence', value)} />
        <SettingField label="Кадров для сравнения" value={values.frames_for_analysis} min={5} max={8} step={1} disabled={saving} onChange={value => set('frames_for_analysis', value)} />
        <SettingField label="Кадров-кандидатов из видео" value={values.candidate_frames} min={5} max={100} step={1} disabled={saving} onChange={value => set('candidate_frames', value)} />
        <p className="setting-note">Кандидаты равномерно берутся из видео и проходят поиск лица и оценку качества. Из пригодных кадров для сравнения выбирается указанное выше число. Большее количество кандидатов увеличивает время обработки и расход памяти.</p>
      </div></section></div>
      {!valid && <p className="inline-warning" role="alert">Проверьте диапазоны: нижняя граница matching должна быть меньше верхней, а кандидатов должно быть не меньше, чем кадров для сравнения.</p>}
      <div className="settings-actions"><button className="primary-button settings-save" type="button" disabled={!valid || !changed || saving} onClick={() => void save()}>{saving ? 'Сохраняем…' : 'Сохранить настройки'}</button><button type="button" disabled={defaultProfile || saving} onClick={() => void restore()}>Восстановить значения по умолчанию</button></div>
      {message && <p className="setting-note" role="status">{message}</p>}
    </> : <p className="setting-note">{outdatedBackend ? 'Локальный backend работает со старой версией API. Перезапустите backend, чтобы применить новые настройки.' : restricted ? 'Редактирование доступно только из локального браузера на этом компьютере.' : 'Загружаем настройки…'}</p>}
    <div className="settings-access"><ShieldCheck size={23} /><div><h3>Обязательная проверка живости</h3><p>Временный порог PAD основан только на bona fide записях. Spoof/replay выборка ещё не проверена; подозрительный PAD требует ручной проверки.</p></div></div>
  </main></OperatorShell>;
}
