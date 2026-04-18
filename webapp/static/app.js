const form = document.getElementById("predict-form");
const imageInput = document.getElementById("image-input");
const analyzeBtn = document.getElementById("analyze-btn");
const statusEl = document.getElementById("status");
const previewWrap = document.getElementById("preview-wrap");
const previewImage = document.getElementById("preview-image");
const results = document.getElementById("results");

const skinPrediction = document.getElementById("skin-prediction");
const undertonePrediction = document.getElementById("undertone-prediction");
const recommendationText = document.getElementById("recommendation-text");
const recommendationNote = document.getElementById("recommendation-note");

imageInput.addEventListener("change", () => {
  const file = imageInput.files[0];
  if (!file) {
    previewWrap.classList.add("hidden");
    return;
  }
  const url = URL.createObjectURL(file);
  previewImage.src = url;
  previewWrap.classList.remove("hidden");
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = imageInput.files[0];
  if (!file) {
    statusEl.textContent = "Please select an image first.";
    return;
  }

  const formData = new FormData();
  formData.append("image", file);

  analyzeBtn.disabled = true;
  statusEl.textContent = "Analyzing image...";
  results.classList.add("hidden");
  recommendationText.innerHTML = "";
  recommendationNote.textContent = "";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!response.ok || !data.ok) {
      statusEl.textContent = data.error || "Prediction failed.";
      return;
    }

    renderRecommendation(data);
    results.classList.remove("hidden");
    statusEl.textContent = "Done.";
  } catch (error) {
    statusEl.textContent = "Request failed. Check server logs.";
  } finally {
    analyzeBtn.disabled = false;
  }
});

function renderRecommendation(data) {
  const skin = data.skin_tone || {};
  const undertone = data.undertone || {};
  const rec = data.recommendations || {};

  if (!skin.ok || !undertone.ok) {
    const errorMsg = skin.error || undertone.error || "Could not detect tone details.";
    skinPrediction.textContent = "-";
    undertonePrediction.textContent = "-";
    recommendationText.innerHTML = `<p>${errorMsg}</p>`;
    return;
  }

  skinPrediction.textContent = skin.prediction;
  undertonePrediction.textContent = undertone.prediction;

  const lines = (rec.text || "No recommendation generated.")
    .split("\n")
    .map((line) => line.trim().replace(/^[-*•]\s+/, ""))
    .filter((line) => line.length > 0);
  recommendationText.innerHTML = lines.map((line) => `<p>${line}</p>`).join("");
  recommendationNote.textContent = "";
}
