FROM python:3.12-slim

# Set the working directory inside the container
WORKDIR /app

# Install the dependencies first, so Docker can reuse this layer when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the code
COPY . .

# Run the Streamlit app on port 8501 and make it reachable from outside the container.
# CORS and XSRF checks are off because the Codespaces address differs from the container's own.
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
