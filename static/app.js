/**
 * app.js — Frontend logic for the Emotion Detector web dashboard.
 * Handles input, API calls, and dynamic UI updates.
 */

document.addEventListener("DOMContentLoaded", () => {
    const analyzeBtn = document.getElementById("analyze-btn");
    const textInput = document.getElementById("text-input");
    const charCount = document.getElementById("char-count");
    const resultSection = document.getElementById("result-section");
    const resultEmoji = document.getElementById("result-emoji");
    const resultEmotion = document.getElementById("result-emotion");
    const resultConfidence = document.getElementById("result-confidence");
    const confidenceBars = document.getElementById("confidence-bars");
    const btnText = document.querySelector(".btn-text");
    const btnLoader = document.getElementById("btn-loader");

    // Emotion color map (Apple-inspired palette)
    const emotionColors = {
        sadness: "#3B82F6",
        joy: "#F59E0B",
        love: "#EC4899",
        anger: "#EF4444",
        fear: "#8B5CF6",
        surprise: "#10B981",
    };

    // Character counter
    textInput.addEventListener("input", () => {
        const len = textInput.value.length;
        charCount.textContent = `${len} / 500`;
    });

    // Keyboard shortcut: Cmd/Ctrl + Enter to analyze
    textInput.addEventListener("keydown", (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
            analyzeBtn.click();
        }
    });

    // Analyze button
    analyzeBtn.addEventListener("click", async () => {
        const text = textInput.value.trim();
        if (!text) {
            textInput.focus();
            return;
        }

        // Loading state
        analyzeBtn.disabled = true;
        btnText.textContent = "Analyzing...";
        btnLoader.hidden = false;
        resultSection.hidden = true;

        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text }),
            });

            if (!response.ok) throw new Error("Prediction failed");

            const data = await response.json();
            displayResult(data);
        } catch (error) {
            console.error("Error:", error);
            resultSection.hidden = false;
            resultEmoji.textContent = "⚠️";
            resultEmotion.textContent = "Error";
            resultEmotion.style.color = "#EF4444";
            resultConfidence.textContent = "Could not analyze text. Is the server running?";
            confidenceBars.innerHTML = "";
        } finally {
            analyzeBtn.disabled = false;
            btnText.textContent = "Analyze Emotion";
            btnLoader.hidden = true;
        }
    });

    function displayResult(data) {
        const color = emotionColors[data.emotion] || "#8E8E93";

        // Update CSS accent variable
        document.documentElement.style.setProperty("--accent", color);
        document.documentElement.style.setProperty(
            "--accent-soft",
            color + "14"
        );

        // Populate result
        resultEmoji.textContent = data.emoji;
        resultEmotion.textContent = data.emotion;
        resultConfidence.textContent = `Confidence: ${data.confidence}%`;

        // Build confidence bars sorted by score
        const scores = Object.entries(data.all_scores).sort(
            (a, b) => b[1] - a[1]
        );

        confidenceBars.innerHTML = scores
            .map(([emotion, score]) => {
                const barColor = emotionColors[emotion] || "#8E8E93";
                return `
                <div class="bar-row">
                    <span class="bar-label">${emotion}</span>
                    <div class="bar-track">
                        <div class="bar-fill" style="width: ${score}%; background: ${barColor};"></div>
                    </div>
                    <span class="bar-value">${score}%</span>
                </div>`;
            })
            .join("");

        // Show with animation (re-trigger by toggling hidden)
        resultSection.hidden = true;
        requestAnimationFrame(() => {
            resultSection.hidden = false;
        });
    }
});
