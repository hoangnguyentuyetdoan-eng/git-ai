'use client';

import { useEffect, useState } from 'react';
import { format } from 'date-fns';

export default function Header() {
  const [time, setTime] = useState<string>('');

  useEffect(() => {
    const update = () => setTime(format(new Date(), 'HH:mm:ss • MMM dd, yyyy'));
    update();
    const interval = setInterval(update, 1000);
    return () => clearInterval(interval);
  }, []);

  return (
    <header className="header">
      <div className="header-inner">
        <div className="logo">
          <div className="logo-icon">⚡</div>
          <span className="logo-text">CryptoForecast AI</span>
        </div>
        <div className="header-right">
          <div className="live-badge">
            <span className="live-dot" />
            LIVE
          </div>
          <div className="last-updated">{time}</div>
        </div>
      </div>
    </header>
  );
}
