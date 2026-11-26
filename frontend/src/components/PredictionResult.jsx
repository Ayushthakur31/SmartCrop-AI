import React from 'react';
import { Sprout, TrendingUp, CheckCircle2, MapPin, Calendar, Compass, Maximize2 } from 'lucide-react';

export default function PredictionResult({ result, lastPayload }) {
  if (!result) return null;

  const { predicted_crop, predicted_yield } = result;

  return (
    <div id="result-section" className="container" style={{ paddingTop: '1rem', paddingBottom: '3rem' }}>
      <div className="result-card">
        <div className="result-header">
          <h3>
            <CheckCircle2 color="#166534" size={26} />
            <span>Chained ML Prediction Results</span>
          </h3>

          <div className="result-badges">
            <span className="result-badge">
              <Compass size={14} style={{ display: 'inline', marginRight: '4px' }} />
              Season: {lastPayload?.season || 'N/A'}
            </span>
            <span className="result-badge">
              <MapPin size={14} style={{ display: 'inline', marginRight: '4px' }} />
              State: {lastPayload?.state || 'N/A'}
            </span>
            <span className="result-badge">
              <Calendar size={14} style={{ display: 'inline', marginRight: '4px' }} />
              Year: {lastPayload?.crop_year || 'N/A'}
            </span>
            <span className="result-badge">
              <Maximize2 size={14} style={{ display: 'inline', marginRight: '4px' }} />
              Area: {lastPayload?.area} Ha
            </span>
          </div>
        </div>

        <div className="result-grid">
          {/* Card 1: Recommended Crop */}
          <div className="result-metric-card">
            <div className="result-metric-label">Stage 1 Recommended Crop</div>
            <div className="result-metric-value">
              <Sprout size={32} color="#15803d" />
              <span>{predicted_crop}</span>
            </div>
          </div>

          {/* Card 2: Estimated Yield */}
          <div className="result-metric-card yield">
            <div className="result-metric-label">Stage 2 Estimated Yield</div>
            <div className="result-metric-value">
              <TrendingUp size={32} color="#0f766e" />
              <span>{typeof predicted_yield === 'number' ? predicted_yield.toFixed(4) : predicted_yield}</span>
            </div>
          </div>
        </div>

        <div className="result-explanation">
          <strong>Chained Inference Flow:</strong> Soil & weather parameters (N, P, K, pH, Temp, Humidity, Rainfall) were evaluated by the <em>Stage 1 Crop Classifier</em> to select <strong>{predicted_crop}</strong>. This recommended crop was then dynamically passed into the <em>Stage 2 Yield Regressor</em> alongside farm parameters (Season: <strong>{lastPayload?.season}</strong>, State: <strong>{lastPayload?.state}</strong>, Area: {lastPayload?.area} Ha) to compute the final estimated yield.
        </div>
      </div>
    </div>
  );
}
