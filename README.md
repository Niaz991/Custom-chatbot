# Chatbot Training and Management Tool

This is a user-friendly tool that allows users to create and manage chatbots for various purposes. It provides functionalities for user management, chatbot training, and real-time interaction with chatbots on your custom data.

## Prerequisites

Before you can run the application, make sure you have the following requirements installed:

- Python 3.x
- Virtual Environment (optional but recommended)

## Getting Started

1. Clone this repository to your local machine:

   ```bash
   git clone https://github.com/Muhtashim009/test-chatbot.git
   cd test-chatbot
   ```

2. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Configure the environment variables by creating a `.env` file. Replace `YOUR_OPENAI_KEY` with your OpenAI API key:

   ```
   OPENAI_API_KEY=YOUR_OPENAI_KEY
   ```

5. Start the application:

   ```bash
   streamlit run main.py
   ```

6. Access the application in your web browser at `http://localhost:8501`.

## User Management

- Use the user management page to create new users or chatbots associated with existing users.
- Select the appropriate radio buttons to create a new user or chatbot.
- Follow the on-screen instructions to complete the process.

## Sources Page

- Access the sources page to train your chatbots.
- Select the user and chatbot you want to train.
- Choose your data source (PDFs, text, website scraping, XML, etc.).
- Click the "Process" button to start the training process.

## Chatbot Page

- Use the chatbot page to interact with your trained chatbots.
- Customize settings like base prompt, model selection, and temperature.
- Query the chatbot and receive responses in real-time.
- Modify settings as needed during interactions.

## Contributing

If you'd like to contribute to this project, please fork the repository and create a pull request with your changes.
