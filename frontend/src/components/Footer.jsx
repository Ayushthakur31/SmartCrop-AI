import React from 'react';
import { Sprout } from 'lucide-react';

export default function Footer() {
  return (
    <footer className="footer">
      <div className="container">
        <div className="footer-grid">
          <div>
            <div className="footer-brand">
              <Sprout size={24} color="#22c55e" />
              <span>SMARTCROP AI</span>
            </div>
            <p className="footer-desc">
              Precision Agricultural Decision Support System. Recommending crops and estimating yield using chained machine learning.
            </p>
          </div>

          <div className="footer-col">
            <h5>Navigation</h5>
            <ul>
              <li><a href="#hero">Home</a></li>
              <li><a href="#predict">Predict</a></li>
              <li><a href="#how-it-works">How It Works</a></li>
              <li><a href="#about">About</a></li>
            </ul>
          </div>

          <div className="footer-col">
            <h5>Tech Stack</h5>
            <ul>
              <li>Frontend: React + Vite</li>
              <li>Backend: FastAPI (Port 8001)</li>
              <li>ML: Scikit-Learn</li>
              <li>Artifacts: Joblib Pipelines</li>
            </ul>
          </div>
        </div>

        <div className="footer-bottom">
          <p>© {new Date().getFullYear()} SmartCrop AI — All Rights Reserved. Built for BTech/Final Year Machine Learning Project.</p>
        </div>
      </div>
    </footer>
  );
}
