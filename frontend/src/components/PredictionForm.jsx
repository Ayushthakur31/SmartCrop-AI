import React, { useState } from 'react';
import { FlaskConical, SunMedium, Tractor, Sparkles, AlertCircle } from 'lucide-react';
import { predictCropAndYield } from '../services/api';

const SEASONS = ['Kharif', 'Rabi', 'Summer', 'Autumn', 'Winter', 'Whole Year', 'Zaid'];

const STATES = [
  'Andhra Pradesh', 'Arunachal Pradesh', 'Assam', 'Bihar', 'Chhattisgarh',
  'Delhi', 'Goa', 'Gujarat', 'Haryana', 'Himachal Pradesh',
  'Jammu and Kashmir', 'Jharkhand', 'Karnataka', 'Kerala', 'Madhya Pradesh',
  'Maharashtra', 'Manipur', 'Meghalaya', 'Mizoram', 'Nagaland',
  'Odisha', 'Puducherry', 'Punjab', 'Sikkim', 'Tamil Nadu',
  'Telangana', 'Tripura', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal'
];

export default function PredictionForm({ onPredictionResult }) {
  const [formData, setFormData] = useState({
    N: 90.0,
    P: 42.0,
    K: 43.0,
    ph: 6.5,
    temperature: 25.0,
    humidity: 80.0,
    rainfall: 200.0,
    annual_rainfall: 1200.0,
    crop_year: 2026,
    season: 'Kharif',
    state: 'Bihar',
    area: 1000.0,
    fertilizer: 50000.0,
    pesticide: 500.0,
  });

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [validationErrors, setValidationErrors] = useState({});

  const handleChange = (e) => {
    const { name, value, type } = e.target;
    let parsedValue = value;

    if (type === 'number') {
      parsedValue = value === '' ? '' : parseFloat(value);
    }

    setFormData((prev) => ({
      ...prev,
      [name]: parsedValue,
    }));

    // Clear specific field validation error when edited
    if (validationErrors[name]) {
      setValidationErrors((prev) => ({ ...prev, [name]: null }));
    }
  };

  const validate = () => {
    const errors = {};

    if (formData.N < 0 || isNaN(formData.N)) errors.N = 'Nitrogen must be ≥ 0';
    if (formData.P < 0 || isNaN(formData.P)) errors.P = 'Phosphorus must be ≥ 0';
    if (formData.K < 0 || isNaN(formData.K)) errors.K = 'Potassium must be ≥ 0';
    if (formData.ph < 0 || formData.ph > 14 || isNaN(formData.ph)) errors.ph = 'pH must be between 0 and 14';

    if (formData.temperature < -10 || formData.temperature > 60 || isNaN(formData.temperature)) {
      errors.temperature = 'Temperature must be between -10°C and 60°C';
    }
    if (formData.humidity < 0 || formData.humidity > 100 || isNaN(formData.humidity)) {
      errors.humidity = 'Humidity must be between 0% and 100%';
    }
    if (formData.rainfall < 0 || isNaN(formData.rainfall)) errors.rainfall = 'Rainfall must be ≥ 0';
    if (formData.annual_rainfall < 0 || isNaN(formData.annual_rainfall)) errors.annual_rainfall = 'Annual rainfall must be ≥ 0';

    if (formData.area <= 0 || isNaN(formData.area)) errors.area = 'Farm Area must be > 0';
    if (formData.fertilizer < 0 || isNaN(formData.fertilizer)) errors.fertilizer = 'Fertilizer must be ≥ 0';
    if (formData.pesticide < 0 || isNaN(formData.pesticide)) errors.pesticide = 'Pesticide must be ≥ 0';
    if (!formData.season) errors.season = 'Please select a season';
    if (!formData.state) errors.state = 'Please select a state';

    setValidationErrors(errors);
    return Object.keys(errors).length === 0;
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(null);

    if (!validate()) {
      return;
    }

    setLoading(true);

    try {
      // Build clean payload matching backend schema
      const payload = {
        N: Number(formData.N),
        P: Number(formData.P),
        K: Number(formData.K),
        temperature: Number(formData.temperature),
        humidity: Number(formData.humidity),
        ph: Number(formData.ph),
        rainfall: Number(formData.rainfall),
        crop_year: Number(formData.crop_year),
        season: String(formData.season), // Ensures dynamic season selection is sent
        state: String(formData.state),
        area: Number(formData.area),
        annual_rainfall: Number(formData.annual_rainfall),
        fertilizer: Number(formData.fertilizer),
        pesticide: Number(formData.pesticide),
      };

      const result = await predictCropAndYield(payload);
      setLoading(false);

      if (onPredictionResult) {
        onPredictionResult(result, payload);
      }
    } catch (err) {
      setLoading(false);
      setError(err.message || 'Failed to complete prediction. Please check your inputs.');
    }
  };

  return (
    <section id="predict" className="section">
      <div className="container">
        <div className="section-header">
          <span className="section-tag">Interactive Prediction Engine</span>
          <h2 className="section-title">Enter Farm & Environmental Parameters</h2>
          <p className="section-desc">
            Fill in the soil composition, weather readings, and farm management parameters below to generate a chained crop recommendation & yield estimate.
          </p>
        </div>

        <div className="form-card">
          <form onSubmit={handleSubmit}>
            <div className="form-sections-grid">

              {/* Section 1: Soil Information */}
              <div className="input-group-box">
                <div className="group-title">
                  <FlaskConical size={20} color="#15803d" />
                  <span>1. Soil Parameters</span>
                </div>

                <div className="field-grid">
                  <div className="form-field">
                    <label className="form-label" htmlFor="N">Nitrogen (N) [kg/ha]</label>
                    <input
                      id="N"
                      type="number"
                      step="0.1"
                      name="N"
                      value={formData.N}
                      onChange={handleChange}
                      className="form-input"
                    />
                    {validationErrors.N && <span className="field-error">{validationErrors.N}</span>}
                  </div>

                  <div className="form-field">
                    <label className="form-label" htmlFor="P">Phosphorus (P) [kg/ha]</label>
                    <input
                      id="P"
                      type="number"
                      step="0.1"
                      name="P"
                      value={formData.P}
                      onChange={handleChange}
                      className="form-input"
                    />
                    {validationErrors.P && <span className="field-error">{validationErrors.P}</span>}
                  </div>

                  <div className="form-field">
                    <label className="form-label" htmlFor="K">Potassium (K) [kg/ha]</label>
                    <input
                      id="K"
                      type="number"
                      step="0.1"
                      name="K"
                      value={formData.K}
                      onChange={handleChange}
                      className="form-input"
                    />
                    {validationErrors.K && <span className="field-error">{validationErrors.K}</span>}
                  </div>

                  <div className="form-field">
                    <label className="form-label" htmlFor="ph">Soil pH (0-14)</label>
                    <input
                      id="ph"
                      type="number"
                      step="0.1"
                      name="ph"
                      value={formData.ph}
                      onChange={handleChange}
                      className="form-input"
                    />
                    {validationErrors.ph && <span className="field-error">{validationErrors.ph}</span>}
                  </div>
                </div>
              </div>

              {/* Section 2: Weather Information */}
              <div className="input-group-box">
                <div className="group-title">
                  <SunMedium size={20} color="#0f766e" />
                  <span>2. Weather Parameters</span>
                </div>

                <div className="field-grid">
                  <div className="form-field">
                    <label className="form-label" htmlFor="temperature">Temperature (°C)</label>
                    <input
                      id="temperature"
                      type="number"
                      step="0.5"
                      name="temperature"
                      value={formData.temperature}
                      onChange={handleChange}
                      className="form-input"
                    />
                    {validationErrors.temperature && <span className="field-error">{validationErrors.temperature}</span>}
                  </div>

                  <div className="form-field">
                    <label className="form-label" htmlFor="humidity">Humidity (%)</label>
                    <input
                      id="humidity"
                      type="number"
                      step="1"
                      name="humidity"
                      value={formData.humidity}
                      onChange={handleChange}
                      className="form-input"
                    />
                    {validationErrors.humidity && <span className="field-error">{validationErrors.humidity}</span>}
                  </div>

                  <div className="form-field">
                    <label className="form-label" htmlFor="rainfall">Season Rainfall (mm)</label>
                    <input
                      id="rainfall"
                      type="number"
                      step="5"
                      name="rainfall"
                      value={formData.rainfall}
                      onChange={handleChange}
                      className="form-input"
                    />
                    {validationErrors.rainfall && <span className="field-error">{validationErrors.rainfall}</span>}
                  </div>

                  <div className="form-field">
                    <label className="form-label" htmlFor="annual_rainfall">Annual Rainfall (mm)</label>
                    <input
                      id="annual_rainfall"
                      type="number"
                      step="10"
                      name="annual_rainfall"
                      value={formData.annual_rainfall}
                      onChange={handleChange}
                      className="form-input"
                    />
                    {validationErrors.annual_rainfall && <span className="field-error">{validationErrors.annual_rainfall}</span>}
                  </div>
                </div>
              </div>

              {/* Section 3: Farm Information */}
              <div className="input-group-box">
                <div className="group-title">
                  <Tractor size={20} color="#d97706" />
                  <span>3. Farm Parameters</span>
                </div>

                <div className="field-grid">
                  <div className="form-field">
                    <label className="form-label" htmlFor="crop_year">Crop Year</label>
                    <input
                      id="crop_year"
                      type="number"
                      step="1"
                      name="crop_year"
                      value={formData.crop_year}
                      onChange={handleChange}
                      className="form-input"
                    />
                  </div>

                  <div className="form-field">
                    <label className="form-label" htmlFor="season">Cropping Season</label>
                    <select
                      id="season"
                      name="season"
                      value={formData.season}
                      onChange={handleChange}
                      className="form-select"
                    >
                      {SEASONS.map((s) => (
                        <option key={s} value={s}>{s}</option>
                      ))}
                    </select>
                    {validationErrors.season && <span className="field-error">{validationErrors.season}</span>}
                  </div>

                  <div className="form-field">
                    <label className="form-label" htmlFor="state">Indian State</label>
                    <select
                      id="state"
                      name="state"
                      value={formData.state}
                      onChange={handleChange}
                      className="form-select"
                    >
                      {STATES.map((st) => (
                        <option key={st} value={st}>{st}</option>
                      ))}
                    </select>
                    {validationErrors.state && <span className="field-error">{validationErrors.state}</span>}
                  </div>

                  <div className="form-field">
                    <label className="form-label" htmlFor="area">Farm Area (Hectares)</label>
                    <input
                      id="area"
                      type="number"
                      step="10"
                      name="area"
                      value={formData.area}
                      onChange={handleChange}
                      className="form-input"
                    />
                    {validationErrors.area && <span className="field-error">{validationErrors.area}</span>}
                  </div>

                  <div className="form-field">
                    <label className="form-label" htmlFor="fertilizer">Fertilizer (kg)</label>
                    <input
                      id="fertilizer"
                      type="number"
                      step="100"
                      name="fertilizer"
                      value={formData.fertilizer}
                      onChange={handleChange}
                      className="form-input"
                    />
                    {validationErrors.fertilizer && <span className="field-error">{validationErrors.fertilizer}</span>}
                  </div>

                  <div className="form-field">
                    <label className="form-label" htmlFor="pesticide">Pesticide (kg)</label>
                    <input
                      id="pesticide"
                      type="number"
                      step="10"
                      name="pesticide"
                      value={formData.pesticide}
                      onChange={handleChange}
                      className="form-input"
                    />
                    {validationErrors.pesticide && <span className="field-error">{validationErrors.pesticide}</span>}
                  </div>
                </div>
              </div>

            </div>

            {/* Error Banner if API error occurred */}
            {error && (
              <div className="error-banner">
                <AlertCircle size={18} style={{ display: 'inline', marginRight: '6px' }} />
                <span>{error}</span>
              </div>
            )}

            {/* Submit Action Area */}
            <div className="form-submit-wrapper">
              {loading ? (
                <div className="loading-box">
                  <div className="spinner"></div>
                  <span>Analyzing soil and farm conditions...</span>
                </div>
              ) : (
                <button type="submit" className="btn-primary" disabled={loading}>
                  <Sparkles size={18} />
                  <span>Predict Crop & Yield</span>
                </button>
              )}
            </div>
          </form>
        </div>
      </div>
    </section>
  );
}
