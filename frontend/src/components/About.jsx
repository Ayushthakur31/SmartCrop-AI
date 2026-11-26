import React from 'react';
import { Cpu, Server, Code2, Database } from 'lucide-react';

export default function About() {
  return (
    <section id="about" className="section">
      <div className="container">
        <div className="section-header">
          <span className="section-tag">Technology Stack & Specifications</span>
          <h2 className="section-title">About SmartCrop AI</h2>
          <p className="section-desc">
            SmartCrop AI is built with modern web technologies and Scikit-Learn machine learning pipelines to support precision agriculture.
          </p>
        </div>

        <div className="steps-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))' }}>
          <div className="step-card">
            <div className="feature-card-icon" style={{ marginBottom: '1rem' }}>
              <Code2 size={24} />
            </div>
            <h4>React + Vite Frontend</h4>
            <p>Modern component-driven user interface built with React 18, Vite, and Lucide React icons for responsive interaction.</p>
          </div>

          <div className="step-card">
            <div className="feature-card-icon" style={{ marginBottom: '1rem' }}>
              <Server size={24} />
            </div>
            <h4>FastAPI Backend API</h4>
            <p>High-performance asynchronous Python REST API with Pydantic schema validation running on port 8001.</p>
          </div>

          <div className="step-card">
            <div className="feature-card-icon" style={{ marginBottom: '1rem' }}>
              <Cpu size={24} />
            </div>
            <h4>Scikit-Learn ML Pipelines</h4>
            <p>Stage 1 Random Forest Classifier (99.5% accuracy) and Stage 2 Gradient Boosting Yield Regressor (R² 0.9669).</p>
          </div>

          <div className="step-card">
            <div className="feature-card-icon" style={{ marginBottom: '1rem' }}>
              <Database size={24} />
            </div>
            <h4>Data Engineering</h4>
            <p>Centralized crop mapping module resolving naming variations across datasets with zero target leakage.</p>
          </div>
        </div>
      </div>
    </section>
  );
}
