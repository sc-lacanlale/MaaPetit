import React from 'react';
import ReactDOM from 'react-dom/client';
import { Provider as TooltipProvider } from '@radix-ui/react-tooltip';
import App from './App';
import MinimapOverlay from './windows/MinimapOverlay';
import './i18n';
import './index.css';
import './maapetit.css';

const isMinimapWindow = new URLSearchParams(window.location.search).get('window') === 'minimap';
if (isMinimapWindow) {
  // 覆写 index.css 中不透明 body 底色，确保 Tauri transparent(true) 真正透明。
  document.documentElement.classList.add('minimap-transparent');
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    {isMinimapWindow ? (
      <MinimapOverlay />
    ) : (
      <TooltipProvider delayDuration={300}>
        <App />
      </TooltipProvider>
    )}
  </React.StrictMode>,
);
