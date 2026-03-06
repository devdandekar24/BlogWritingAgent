# Blog Writing Agent

Blog Writing Agent is an automated, AI-powered system that generates high-quality, comprehensive technical blogs using a multi-agent workflow. It consists of a robust LangGraph-based backend and an intuitive user interface built with Streamlit.

## Features

- **Multi-Agent Workflow**: Utilizes LangGraph to orchestrate a pipeline of specialized AI agents (Router, Researcher, Planner, Writer, Image Planner, and Formatter) to produce structured and well-researched blog posts.
- **Automated Web Research**: Integrates with Tavily Search API to gather up-to-date and relevant information, ensuring the generated blogs are accurate and grounded in recent evidence.
- **Intelligent Planning**: Automatically creates a detailed structure for the blog, including title, target audience, tone, and specific sections (tasks) with target word counts and research requirements.
- **Section-by-Section Writing**: Generates content section-by-section based on the established plan and gathered evidence for a high-quality, coherent output.
- **Integrated Image Generation**: Plans and generates relevant images to accompany the blog content, automatically placing them within the final markdown document.
- **Interactive UI**: A Streamlit frontend that allows users to easily input topics, monitor the generation progress in real-time, preview the markdown, and view the underlying plan and research evidence.
- **Export Options**: Download the final blog as a standalone Markdown (`.md`) file or as a bundled ZIP file containing both the markdown and the generated local images.
- **History Management**: Browse, load, and preview previously generated blogs directly from the UI.

## Project Structure

- `bwa_backend.py`: The core engine powered by LangGraph. It manages the agent state and the execution flow of the various nodes (routing, researching, planning, writing, image generation, and formatting).
- `bwa_frontend.py`: The Streamlit web application providing a user-friendly interface to interact with the backend agent.

## Setup & Execution

Ensure you have the necessary environment variables set in your `.env` file for the LLM providers and search APIs (e.g., `GROQ_API_KEY_1`, `TAVILY_API_KEY`).

1. Activate your virtual environment (e.g., `myenv`).
2. Install the required dependencies (such as `streamlit`, `langgraph`, `pandas`, `requests`).
3. Run the Streamlit frontend:
   ```bash
   streamlit run bwa_frontend.py
   ```
