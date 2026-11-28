
AI Customer Support Voice Agent

AI Customer Support Voice Agent is a real-time conversational AI application designed to simulate natural, human-like voice interactions between customers and AI assistants.

The project demonstrates how Voice Activity Detection (VAD), Speech-to-Text (STT), Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), and Text-to-Speech (TTS) can be integrated to build intelligent voice agents capable of listening, understanding, processing information, and responding through natural speech.


<img width="1672" height="941" alt="AI Customer Support Voice Agent Architecture" src="https://github.com/user-attachments/assets/ffe3d6ef-d5ca-48c7-88d8-86555c188e2a" />


The application uses LiveKit for real-time voice communication, Google Gemini API for AI response generation, Deepgram Nova 3 for speech recognition, Inworld for speech synthesis, LangChain and LangGraph for AI workflow orchestration, Sentence Transformers for embedding generation, and ChromaDB for storing and retrieving document embeddings.

The current implementation uses Synthetic Company data  as its knowledge source. PDF documents are processed, converted into embeddings, and stored in ChromaDB, allowing the AI agent to retrieve relevant information and generate context-aware responses to customer questions.

The architecture is designed to be adaptable across different companies and domains by changing the knowledge sources, AI configuration, business logic, and integrations. The long-term vision is to develop a reusable real-time voice AI framework that can support customer service, technical support, product enquiries, and business automation across multiple industries


<img width="1536" height="1024" alt="AI_Voice_Agent_Architecture_Fixed" src="https://github.com/user-attachments/assets/291af9ed-916a-4e42-a023-0c24aca20a01" />



Requirements::

- Python 3.10 or newer.
- A Google AI API key for Gemini.
- A LiveKit Cloud project with its WebSocket URL, API key, and API secret.
- Network access for LiveKit voice sessions and first time model downloads.

The voice worker uses LiveKit Inference for Deepgram Nova 3 speech recognition and Inworld text to speech. The local RAG command and voice worker both require the configured Google Gemini key and LiveKit settings because `config.py` validates these settings when imported.

Install::

Run from the repository root in PowerShell:

powershell


py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt



Configure::

Create a `.env` file in the repository root. Add your own credentials and settings:

.env :
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=your-livekit-api-key
LIVEKIT_API_SECRET=your-livekit-api-secret
GOOGLE_API_KEY=your-google-ai-api-key

Ingest the data::

The ingestion script reads PDF files directly inside `DOCS_DIR` (default: `docs`). It parses them with Docling, creates hierarchical chunks, embeds the chunks with the configured Sentence Transformers model, and writes them to the configured local ChromaDB collection.

powershell::


python "docs ingest.py"


The script recreates the configured collection each time, replacing its contents. Stop the voice worker before ingesting again because it keeps the local ChromaDB database open. A successful run prints the number of indexed points.

Run the application::

Start the LiveKit voice worker in one terminal:

powershell


python -m V_agent.main dev


Start the browser UI server in a second terminal:


powershell


python -m V_agent.web



Knowledge base development flow ::

The knowledge base is prepared separately from live calls. `docs ingest.py` scans the top level of `DOCS_DIR` for PDF files, parses each with Docling, creates heading-aware hierarchical chunks, embeds each chunk, and stores vectors and text payloads in the local ChromaDB collection. The voice workflow reuses those stored vectors at runtime to find context for each question.

Re-running ingestion recreates the configured collection and replaces its contents. Stop the LiveKit worker before ingesting because the worker holds the local ChromaDB database open.

<img width="1300" height="649" alt="Screenshot 2026-11-24 223614" src="https://github.com/user-attachments/assets/48cfdd57-e687-470f-b096-bf08e8874ad9" />



## Project Demo

[▶️ Watch AI Customer Support Voice Agent Demo]([Screen Recording 2026-11-24 222909.mp4](https://github.com/saikodavati521/ai-customer-support-voice-agent/blob/3ec12f9a5893c554baa54626d28a6c723e11ce09/Screen%20Recording%202026-11-24%20222909.mp4))


Scope ::

The architecture can be extended to support real phone numbers, SIP trunking, inbound and outbound call routing, cloud deployment, and production-level security. With additional telephony integration, infrastructure, and security configurations, the prototype can evolve into a scalable AI-powered customer support system for real-world business applications.
