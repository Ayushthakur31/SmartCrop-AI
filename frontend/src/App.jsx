import React, { useState } from 'react';
import Navbar from './components/Navbar';
import Hero from './components/Hero';
import PredictionForm from './components/PredictionForm';
import PredictionResult from './components/PredictionResult';
import HowItWorks from './components/HowItWorks';
import About from './components/About';
import Footer from './components/Footer';

export default function App() {
  const [predictionResult, setPredictionResult] = useState(null);
  const [lastPayload, setLastPayload] = useState(null);

  const handlePredictionResult = (result, payload) => {
    setPredictionResult(result);
    setLastPayload(payload);

    // Scroll smoothly to result card
    setTimeout(() => {
      const resultElem = document.getElementById('result-section');
      if (resultElem) {
        resultElem.scrollIntoView({ behavior: 'smooth' });
      }
    }, 100);
  };

  return (
    <div className="app-root">
      <Navbar />
      <Hero />
      <PredictionForm onPredictionResult={handlePredictionResult} />
      <PredictionResult result={predictionResult} lastPayload={lastPayload} />
      <HowItWorks />
      <About />
      <Footer />
    </div>
  );
}
