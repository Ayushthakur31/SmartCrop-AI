import React from 'react';

export default function HowItWorks() {
  const steps = [
    {
      num: '01',
      title: 'Enter Soil & Weather Inputs',
      desc: 'Provide soil nutrient levels (N, P, K, pH) and environmental weather conditions (Temperature, Humidity, Rainfall).',
    },
    {
      num: '02',
      title: 'Stage 1: Crop Recommendation',
      desc: 'Random Forest Classifier evaluates soil & weather parameters to recommend the optimal crop among 12 normalized common crops.',
    },
    {
      num: '03',
      title: 'Recommended Crop Output',
      desc: 'The classification model outputs the canonical recommended crop label (e.g., Rice, Jute, Maize, Cotton, Gram).',
    },
    {
      num: '04',
      title: 'Stage 2: Yield Regression',
      desc: 'The predicted crop label is chained into the Gradient Boosting Regressor alongside farm features (Season, State, Area, Inputs).',
    },
    {
      num: '05',
      title: 'Final Estimated Yield',
      desc: 'The system returns the final calculated yield value for farm planning and decision support.',
    },
  ];

  return (
    <section id="how-it-works" className="section" style={{ background: '#f1f5f9' }}>
      <div className="container">
        <div className="section-header">
          <span className="section-tag">System Architecture</span>
          <h2 className="section-title">How SmartCrop AI Works</h2>
          <p className="section-desc">
            A transparent two-stage Machine Learning system designed to eliminate target leakage and provide end-to-end decision support.
          </p>
        </div>

        <div className="steps-grid">
          {steps.map((step) => (
            <div key={step.num} className="step-card">
              <div className="step-num">{step.num}</div>
              <h4>{step.title}</h4>
              <p>{step.desc}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
