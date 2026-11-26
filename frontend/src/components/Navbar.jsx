import React, { useState, useEffect } from 'react';
import { Sprout, Activity } from 'lucide-react';
import { checkHealth } from '../services/api';

export default function Navbar() {
  const [backendHealthy, setBackendHealthy] = useState(null);

  useEffect(() => {
    checkHealth()
      .then(() => setBackendHealthy(true))
      .catch(() => setBackendHealthy(false));
  }, []);

  return (
    <nav className="navbar">
      <div className="container navbar-inner">
        <a href="#hero" className="brand">
          <div className="brand-icon">
            <Sprout size={22} />
          </div>
          <span>SMARTCROP AI</span>
        </a>

        <ul className="nav-links">
          <li><a href="#hero" className="nav-link">Home</a></li>
          <li><a href="#predict" className="nav-link">Predict</a></li>
          <li><a href="#how-it-works" className="nav-link">How It Works</a></li>
          <li><a href="#about" className="nav-link">About</a></li>
        </ul>

        <div className="nav-status">
          <Activity size={15} />
          <span>
            {backendHealthy === null
              ? 'Checking API...'
              : backendHealthy
              ? 'Backend API Connected'
              : 'API Offline (Port 8001)'}
          </span>
          <span
            className="status-dot"
            style={{
              backgroundColor:
                backendHealthy === true
                  ? '#22c55e'
                  : backendHealthy === false
                  ? '#ef4444'
                  : '#f59e0b',
              boxShadow:
                backendHealthy === true
                  ? '0 0 8px #22c55e'
                  : backendHealthy === false
                  ? '0 0 8px #ef4444'
                  : '0 0 8px #f59e0b',
            }}
          />
        </div>
      </div>
    </nav>
  );
}
