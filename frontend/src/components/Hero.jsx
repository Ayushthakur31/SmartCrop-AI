import React from 'react';
import { ArrowRight, Sparkles, Cpu, ShieldCheck, BarChart3 } from 'lucide-react';

export default function Hero() {
  return (
    <header id="hero" className="hero-section">
      <div className="container hero-grid">
        <div>
          <div className="hero-badge">
            <Sparkles size={16} />
            <span>Two-Stage Chained Machine Learning System</span>
          </div>

          <h1 className="hero-title">
            SmartCrop AI — <span>Crop Recommendation & Yield Prediction</span>
          </h1>

          <p className="hero-desc">
            SmartCrop AI uses soil nutrients, local weather metrics, and farm management data to recommend
            the optimal crop and estimate expected agricultural yield using chained machine learning.
          </p>

          <div className="hero-actions">
            <a href="#predict" className="btn-primary">
              <span>Start Prediction</span>
              <ArrowRight size={18} />
            </a>
            <a href="#how-it-works" className="btn-secondary">
              How It Works
            </a>
          </div>
        </div>

        <div className="hero-cards">
          <div className="feature-card">
            <div className="feature-card-icon">
              <Cpu size={24} />
            </div>
            <div className="feature-card-content">
              <h4>Stage 1: Crop Classification</h4>
              <p>Random Forest model evaluating N, P, K, pH, Temperature, Humidity, and Rainfall.</p>
            </div>
          </div>

          <div className="feature-card">
            <div className="feature-card-icon">
              <BarChart3 size={24} />
            </div>
            <div className="feature-card-content">
              <h4>Stage 2: Yield Regression</h4>
              <p>Gradient Boosting model chaining Predicted Crop alongside Farm Area, Season, State, and Inputs.</p>
            </div>
          </div>

          <div className="feature-card">
            <div className="feature-card-icon">
              <ShieldCheck size={24} />
            </div>
            <div className="feature-card-content">
              <h4>Target Leakage Protection</h4>
              <p>Production feature strictly disabled by default to ensure real-world predictive validity.</p>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
}
