import { useEffect, useState } from 'react';
import { Route, Router as WouterRouter, Switch } from 'wouter';

import { VerificationPage } from '@/pages/verification';
import { SettingsPage } from '@/pages/settings';
import { loadVerificationConfig, type VerificationConfig } from '@/lib/verification-api';

function AppRoutes() {
  const [config, setConfig] = useState<VerificationConfig | null>(null);
  const [error, setError] = useState<string | null>(null);
  const reload = () => {
    void loadVerificationConfig().then(value => { setConfig(value); setError(null); })
      .catch(() => { setConfig(null); setError('Локальный backend недоступен.'); });
  };
  useEffect(() => { reload(); }, []);
  const props = { config, configError: error, reloadConfig: reload };
  return <Switch>
    <Route path="/"><VerificationPage {...props} /></Route>
    <Route path="/settings"><SettingsPage {...props} /></Route>
    <Route><VerificationPage {...props} /></Route>
  </Switch>;
}

export default function App() {
  return <WouterRouter base={import.meta.env.BASE_URL.replace(/\/$/, '')}>
    <AppRoutes />
  </WouterRouter>;
}
