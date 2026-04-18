import type { Metadata } from 'next';
import './globals.css';
import Header from '@/components/Header';

export const metadata: Metadata = {
  title: 'CryptoForecast AI — Real-Time Price Predictions',
  description:
    'AI-powered real-time price forecasting for the top 10 crypto protocols. Using machine learning models to predict Bitcoin, Ethereum, Solana and more.',
  keywords: [
    'crypto', 'forecast', 'AI', 'machine learning', 'Bitcoin', 'Ethereum',
    'price prediction', 'real-time', 'deep learning',
  ],
  openGraph: {
    title: 'CryptoForecast AI — Real-Time Price Predictions',
    description: 'AI-powered real-time crypto price forecasting for top protocols.',
    type: 'website',
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>
        <div className="app-container">
          <Header />
          <main className="main-content">{children}</main>
          <footer className="footer">
            <div className="footer-inner">
              <p>
                © {new Date().getFullYear()} <strong>CryptoForecast AI</strong> —
                Powered by Machine Learning &amp; CoinGecko Data
              </p>
              <p style={{ marginTop: 8, fontSize: '0.7rem' }}>
                Disclaimer: Forecasts are for educational purposes only. Not financial advice.
              </p>
            </div>
          </footer>
        </div>
      </body>
    </html>
  );
}
