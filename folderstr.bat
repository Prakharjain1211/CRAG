@echo off
echo Creating folder structure for crag-agent...

REM Create root directory
mkdir crag-agent
cd crag-agent

REM Create app directory and subdirectories
mkdir app
mkdir app\graph
mkdir app\nodes
mkdir app\retrieval
mkdir app\llm
mkdir app\tools
mkdir app\api
mkdir app\utils

REM Create data directory and subdirectories
mkdir data
mkdir data\documents
mkdir data\chroma

REM Create scripts directory
mkdir scripts

REM Create tests directory
mkdir tests

REM Create __init__.py files
echo. > app\__init__.py
echo. > app\graph\__init__.py
echo. > app\nodes\__init__.py
echo. > app\retrieval\__init__.py
echo. > app\llm\__init__.py
echo. > app\tools\__init__.py
echo. > app\api\__init__.py
echo. > app\utils\__init__.py
echo. > tests\__init__.py

REM Create Python files with basic content
echo # Main application entry point > app\main.py
echo # Configuration settings > app\config.py
echo # Graph definition > app\graph\graph.py
echo # State management > app\graph\state.py
echo # Routing logic > app\graph\router.py
echo # Retrieval node > app\nodes\retrieve.py
echo # Grading node > app\nodes\grade.py
echo # Web search node > app\nodes\web_search.py
echo # Generate node > app\nodes\generate.py
echo # Transform node > app\nodes\transform.py
echo # Vector store setup > app\retrieval\vectorstore.py
echo # Retriever implementation > app\retrieval\retriever.py
echo # Embeddings configuration > app\retrieval\embeddings.py
echo # LLM models > app\llm\models.py
echo # Prompts > app\llm\prompts.py
echo # Web search tool > app\tools\web_search.py
echo # API routes > app\api\routes.py
echo # API schemas > app\api\schemas.py
echo # Logger utility > app\utils\logger.py

REM Create scripts
echo # Ingest documents > scripts\ingest.py
echo # Test retrieval > scripts\test_retrieval.py

REM Create test files
echo # Test retrieval > tests\test_retrieval.py
echo # Test grading > tests\test_grading.py
echo # Test graph > tests\test_graph.py

REM Create root files
echo # Environment variables > .env
echo # Example environment variables > .env.example
echo # Git ignore > .gitignore
echo # Python dependencies > requirements.txt
echo # Project README > README.md
echo # LangGraph configuration > langgraph.json

REM Create placeholder documents
echo. > data\documents\document1.pdf
echo. > data\documents\document2.pdf
echo. > data\documents\document3.pdf

echo.
echo Folder structure created successfully!
echo.
echo Directory structure:
tree /F

pause
