#!/bin/bash

# PDF RAG System Startup Script

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if .env file exists
check_env() {
    if [ ! -f ".env" ]; then
        log_warning ".env file not found. Creating from template..."
        cp .env .env.example
        log_warning "Please edit .env file with your configuration before running again."
        exit 1
    fi
    log_success ".env file found"
}

# Check if required commands exist
check_dependencies() {
    log_info "Checking dependencies..."

    if ! command -v python3 &> /dev/null; then
        log_error "Python 3 is not installed"
        exit 1
    fi

    if ! command -v pip &> /dev/null; then
        log_error "pip is not installed"
        exit 1
    fi

    log_success "Dependencies check passed"
}

# Install Python requirements
install_requirements() {
    log_info "Installing Python requirements..."
    pip install -r requirements.txt
    log_success "Requirements installed"
}

# Create necessary directories
create_directories() {
    log_info "Creating necessary directories..."
    mkdir -p uploads logs
    log_success "Directories created"
}

# Check Elasticsearch connection
check_elasticsearch() {
    log_info "Checking Elasticsearch connection..."

    # Source environment variables
    source .env

    ELASTICSEARCH_URL=${ELASTICSEARCH_URL:-"http://localhost:9200"}

    if curl -f -s "$ELASTICSEARCH_URL/_cluster/health" > /dev/null 2>&1; then
        log_success "Elasticsearch is running"
    else
        log_warning "Elasticsearch is not running at $ELASTICSEARCH_URL"
        log_info "You can start it with Docker: docker run -d --name elasticsearch -p 9200:9200 -e 'discovery.type=single-node' -e 'xpack.security.enabled=false' docker.elastic.co/elasticsearch/elasticsearch:8.11.0"
    fi
}

# Start FastAPI server
start_fastapi() {
    log_info "Starting FastAPI server..."
    python -c "
import sys
sys.path.append('.')
import uvicorn
from main import app
from config import config

uvicorn.run(
    'main:app',
    host=config.HOST,
    port=config.PORT,
    reload=config.DEBUG,
    log_level='info'
)
" &
    FASTAPI_PID=$!
    echo $FASTAPI_PID > .fastapi.pid
    log_success "FastAPI server started (PID: $FASTAPI_PID)"
}

# Start Streamlit app
start_streamlit() {
    log_info "Starting Streamlit app..."
    streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0 &
    STREAMLIT_PID=$!
    echo $STREAMLIT_PID > .streamlit.pid
    log_success "Streamlit app started (PID: $STREAMLIT_PID)"
}

# Stop services
stop_services() {
    log_info "Stopping services..."

    if [ -f ".fastapi.pid" ]; then
        FASTAPI_PID=$(cat .fastapi.pid)
        if kill -0 $FASTAPI_PID 2>/dev/null; then
            kill $FASTAPI_PID
            log_success "FastAPI server stopped"
        fi
        rm -f .fastapi.pid
    fi

    if [ -f ".streamlit.pid" ]; then
        STREAMLIT_PID=$(cat .streamlit.pid)
        if kill -0 $STREAMLIT_PID 2>/dev/null; then
            kill $STREAMLIT_PID
            log_success "Streamlit app stopped"
        fi
        rm -f .streamlit.pid
    fi
}

# Docker commands
docker_up() {
    log_info "Starting services with Docker Compose..."
    docker-compose up -d
    log_success "Services started with Docker"
}

docker_down() {
    log_info "Stopping Docker services..."
    docker-compose down
    log_success "Docker services stopped"
}

docker_logs() {
    docker-compose logs -f
}

# Main execution
case "${1:-dev}" in
    "dev")
        log_info "Starting development environment..."
        check_env
        check_dependencies
        install_requirements
        create_directories
        check_elasticsearch

        # Trap to cleanup on exit
        trap stop_services EXIT

        start_fastapi
        sleep 3
        start_streamlit

        log_success "Development environment started!"
        log_info "FastAPI: http://localhost:8000"
        log_info "Streamlit: http://localhost:8501"
        log_info "API Docs: http://localhost:8000/docs"
        log_info "Press Ctrl+C to stop all services"

        # Wait for user interrupt
        while true; do
            sleep 1
        done
        ;;

    "docker")
        docker_up
        ;;

    "docker-down")
        docker_down
        ;;

    "logs")
        docker_logs
        ;;

    "stop")
        stop_services
        ;;

    "install")
        check_dependencies
        install_requirements
        create_directories
        log_success "Installation complete"
        ;;

    "test")
        log_info "Running API tests..."
        python test_api.py
        ;;

    *)
        echo "Usage: $0 {dev|docker|docker-down|logs|stop|install|test}"
        echo ""
        echo "Commands:"
        echo "  dev         - Start development environment (FastAPI + Streamlit)"
        echo "  docker      - Start services using Docker Compose"
        echo "  docker-down - Stop Docker services"
        echo "  logs        - Show Docker logs"
        echo "  stop        - Stop running services"
        echo "  install     - Install dependencies and setup"
        echo "  test        - Run API tests"
        exit 1
        ;;
esac