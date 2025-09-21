async function analyzeSentiment() {
    const review = document.getElementById('review').value;
    const resultDiv = document.getElementById('result');
    
    resultDiv.textContent = "Analyzing...";

    try {
        const response = await fetch('http://127.0.0.1:5000/analyze', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ review }),
        });

        const data = await response.json();

        if (response.ok) {
            resultDiv.innerHTML = `<strong>Sentiment:</strong> ${data.sentiment} <br> 
                                   <strong>Confidence:</strong> ${(data.confidence * 100).toFixed(2)}%`;
        } else {
            resultDiv.textContent = data.error || "An error occurred.";
        }
    } catch (error) {
        resultDiv.textContent = "Error: Unable to connect to the server.";
    }
}

// Dark Mode Toggle
function toggleTheme() {
    const body = document.body;
    const themeToggle = document.getElementById('themeToggle');

    body.classList.toggle('dark');
    themeToggle.textContent = body.classList.contains('dark') ? 'Light Mode' : 'Dark Mode';
}
