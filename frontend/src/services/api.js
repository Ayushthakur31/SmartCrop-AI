/**
 * Centralized API Service for SmartCrop AI FastAPI Backend.
 */

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8001";

/**
 * Check backend health status.
 */
export async function checkHealth() {
  try {
    const response = await fetch(`${API_BASE_URL}/health`, {
      method: "GET",
    });
    if (!response.ok) {
      throw new Error(`Health check failed with status: ${response.status}`);
    }
    return await response.json();
  } catch (error) {
    console.error("API Health Check Error:", error);
    throw new Error("Unable to connect to SmartCrop AI backend. Please verify FastAPI is running on port 8001.");
  }
}

/**
 * Send soil, weather, and farm inputs to FastAPI /predict endpoint.
 * Returns { predicted_crop: string, predicted_yield: number }.
 */
export async function predictCropAndYield(payload) {
  try {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      let errorMessage = `Server error (${response.status})`;
      try {
        const errorData = await response.json();
        if (errorData && errorData.detail) {
          if (Array.isArray(errorData.detail)) {
            errorMessage = errorData.detail.map((err) => `${err.loc.join(" -> ")}: ${err.msg}`).join("; ");
          } else {
            errorMessage = errorData.detail;
          }
        }
      } catch (parseErr) {
        // Fallback to text if JSON parsing fails
      }
      throw new Error(errorMessage);
    }

    return await response.json();
  } catch (error) {
    console.error("API Predict Call Error:", error);
    if (error.message.includes("Failed to fetch") || error.message.includes("NetworkError")) {
      throw new Error("Unable to connect to SmartCrop AI backend. Please make sure FastAPI is running on port 8001.");
    }
    throw error;
  }
}
