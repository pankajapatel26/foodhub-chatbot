FROM python:3.12-slim

# Set the working directory inside the container
WORKDIR /app

# Install the dependencies first, so Docker can reuse this layer when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the code and the database
COPY . .

# One worker, because chats are kept in memory. Threads let it serve several customers at once.
# The long timeout allows for waits on the Groq rate limit.
CMD ["gunicorn", "-w", "1", "--threads", "8", "--timeout", "300", "-b", "0.0.0.0:7860", "app:foodhub_chatbot_api"]
