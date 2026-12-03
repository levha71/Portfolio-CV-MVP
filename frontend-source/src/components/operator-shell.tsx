import type { ReactNode } from 'react';
import { Link } from 'wouter';
import { Fingerprint, LockKeyhole } from 'lucide-react';
import type { VerificationConfig } from '@/lib/verification-api';

export function OperatorShell({ children, current, config }: {
  children: ReactNode;
  current: 'check' | 'settings';
  config: VerificationConfig | null;
}) {
  return <div className="app-shell">
    <header className="app-header">
      <div className="brand"><span className="brand-icon"><Fingerprint size={24} strokeWidth={1.8} /></span>
        <span><strong>Portfolio-CV-MVP</strong><small>ДЕМОНСТРАЦИОННЫЙ CV MVP</small></span></div>
      <nav className="top-nav" aria-label="Разделы">
        <Link href="/" className={current === 'check' ? 'active' : ''}>Проверка</Link>
        <Link href="/settings" className={current === 'settings' ? 'active' : ''}>Настройки верификации</Link>
      </nav>
      <div className={`backend-pill ${config?.model_directory_set ? 'is-ready' : ''}`}>
        <span className="status-dot" />{config?.model_directory_set ? 'Локальный режим' : 'Модели не подключены'}
      </div>
    </header>
    {children}
    <footer className="app-footer">
      <span><LockKeyhole size={14} /> Временные файлы локального backend удаляются после запроса.</span>
      <span>Локальный MVP · решения основаны на временных порогах и требуют подтверждения перед production</span>
    </footer>
  </div>;
}
