# AI-Powered Outfit Search

A full-stack AI application for outfit-of-the-day (OOTD) discovery through natural-language queries and uploaded clothing photos. The system integrates automated web scraping, image preprocessing, AI-powered indexing, hybrid retrieval, and a browser-based interface that displays outfit images alongside generated styling explanations.

**Core stack:** Python · Flask · JavaScript · HTML/CSS · Tailwind CSS · Selenium · YOLOv8 · OpenAI API · SQLite · BM25

## Application Demo

![Application demo showing outfit search and recommendation results](docs/UI%20Display.gif)

[Watch the full 40-second demo (MP4)](docs/UI%20Display.mp4)

The application supports two search modes through a shared web interface:

- **Text search:** Enter a natural-language request, such as `Show me an OOTD featuring green sneakers.`
- **Image search:** Upload a clothing photo to retrieve related outfit combinations and styling explanations based on attributes such as color, style, and pattern.

## Engineering Highlights

- **Web scraping & browser automation:** Used Selenium to handle JavaScript-rendered Pinterest content, infinite scrolling, and lazy loading, with multiple strategies for extracting image URLs.
- **Frontend development & API integration:** Built a responsive HTML/JavaScript interface with Tailwind CSS and custom CSS, using the Fetch API to connect text search, image uploads, and recommendation display to the backend.
- **End-to-end data processing:** Integrated image downloading, YOLOv8 person detection, GPT-4o image captioning, text tokenization, and embedding generation to build a searchable SQLite-backed collection of 50 outfit images.
- **Multimodal retrieval & generation:** Combined BM25 keyword retrieval and cosine similarity-based semantic retrieval, with a shared search pipeline for text and image inputs and retrieval-augmented explanations.

## System Architecture

![Overall architecture](docs/architecture.png)

The application separates **offline data preparation** from **online search and recommendation**. Images are collected, processed, and indexed independently of user requests, while the web backend uses the prepared data to serve searches without repeating the collection and indexing workflow.

| Pipeline | Workflow |
| --- | --- |
| Offline indexing | Pinterest → Selenium → image download → YOLOv8 filtering → GPT-4o captions → tokens and embeddings → SQLite |
| Online retrieval | Text query or uploaded image → query processing → BM25 and vector search → candidate aggregation → AI-generated explanations → web interface |

## Technical Implementation

### 1. Web Scraping & Image Preprocessing

![Web scraping and preprocessing workflow](docs/crawl.png)

- **Dynamic content loading:** Selenium WebDriver scrolls through Pinterest pages to load additional images through infinite scrolling and lazy loading.
- **Image extraction:** Uses regular expressions, DOM containers, and HTML `img` tags to extract image identifiers or URLs from loaded content.
- **Image downloading:** Reconstructs direct image URLs from extracted identifiers and downloads images using Python Requests.
- **Computer vision filtering:** Applies YOLOv8 person detection to filter out images containing people and focus the dataset on clothing-only outfit compositions.

**Design rationale:** Browser automation supports dynamically rendered pages, while multiple extraction strategies reduce reliance on a single HTML structure. Filtering keeps the indexed collection focused on outfit items rather than people.

### 2. Frontend & Backend Integration

The browser interface is built with HTML, JavaScript, Tailwind CSS, and custom CSS. It supports natural-language input, clothing photo uploads, and the display of retrieved images with AI-generated styling explanations.

The frontend uses the JavaScript Fetch API to communicate with the Python backend over HTTP. Text and image search are exposed through dedicated endpoints, while both workflows reuse the same retrieval and recommendation logic.

**Design rationale:** A lightweight frontend keeps the interface straightforward, while separating browser interactions from server-side AI processing and database access.

### 3. AI Image Indexing

GPT-4o converts outfit images into natural-language descriptions. Each description is tokenized for lexical retrieval and converted into an embedding using `text-embedding-ada-002` for semantic retrieval.

| SQLite database | Stored data |
| --- | --- |
| `image_info.db` | Image identifiers, descriptions, tokens, and local image paths |
| `image_embedding.db` | Embeddings generated from image descriptions |

**Design rationale:** Using captions as a common representation allows image and text inputs to share the same text-based retrieval pipeline. SQLite provides lightweight local storage without requiring a separate database service.

<details>
<summary>Image indexing workflow</summary>

![Image indexing and storage workflow](docs/store.png)

</details>

### 4. Hybrid Retrieval & RAG

1. For an uploaded photo, GPT-4o first generates a textual description. A text query enters the retrieval pipeline directly.
2. BM25 ranks indexed descriptions using token matching, while semantic search ranks their embeddings using cosine similarity.
3. Each retrieval method returns its top two candidates. The two result sets are combined and duplicate images are removed.
4. Retrieved descriptions and the user query are passed to GPT-4o-mini to generate contextual styling explanations using retrieval-augmented generation (RAG).
5. The matching outfit images and explanations are returned to the web interface.

**Design rationale:** Lexical retrieval targets explicit clothing attributes, while semantic retrieval captures related wording and concepts. Reusing the same search pipeline for both input types avoids duplicating retrieval logic.

<details>
<summary>Search and recommendation workflow</summary>

![Hybrid search and recommendation workflow](docs/search.png)

</details>

## API Design

| Method | Endpoint | Responsibility |
| --- | --- | --- |
| `GET` | `/` | Serve the main web interface |
| `POST` | `/search` | Process a text query and return outfit recommendations with explanations |
| `POST` | `/upload` | Handle uploaded clothing images |
| `POST` | `/search_by_image` | Retrieve outfit recommendations based on an uploaded image |

![API request sequence diagram](docs/sequence-diagram.png)

The HTTP interface focuses on user-facing operations. Data collection, image processing, and database indexing are kept as backend functions and scripts rather than exposed as public endpoints. This separates interactive requests from offline data preparation and supports reuse of the underlying search logic.

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Frontend | HTML, JavaScript, Tailwind CSS, custom CSS, Fetch API, Font Awesome |
| Backend | Python, Flask |
| Web scraping | Selenium, regular expressions, DOM extraction, Requests |
| Computer vision | YOLOv8 |
| AI services | GPT-4o, GPT-4o-mini, `text-embedding-ada-002` |
| Information retrieval | BM25, text embeddings, cosine similarity, candidate deduplication |
| Storage | SQLite, local image files |

## Project Structure

```text
ai-outfit-search/
├── app.py                      # Web application and API endpoints
├── Spider.py                   # Pinterest image collection
├── download.py                 # Image downloading
├── Image2Text.py               # AI image captioning and text processing
├── Text2Embedding.py           # Embedding generation
├── requirements.txt
├── .gitignore
├── README.md
├── docs/                       # Architecture diagrams and application demos
├── templates/
│   └── index.html              # Main web interface
└── static/
    ├── config.json             # Local application configuration
    ├── css/style.css            # Custom frontend styles
    ├── data/
    │   ├── image_info.db        # Image descriptions and tokens
    │   ├── image_embedding.db   # Description embeddings
    │   └── selected_images/     # Indexed outfit images
    ├── images/                 # Downloaded images
    ├── images_no_person/        # Filtered images
    ├── models/                 # YOLOv8 model weights
    ├── prompts/                # Captioning and recommendation prompts
    └── uploads/                # Local runtime uploads
```

## Getting Started

### 1. Install dependencies

Clone or download the repository and run the following commands from its root directory. The original development environment uses **Python 3.12.6**.

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### 2. Configure the OpenAI API

Edit `static/config.json` and supply your own OpenAI API key:

```json
{
    "OPENAI_API_KEY": "YOUR_OPENAI_API_KEY",
    "Text_DB_Name": "image_info.db",
    "Embedding_DB_Name": "image_embedding.db"
}
```

OpenAI API access and usage charges are the responsibility of the user. Never commit a populated configuration file or share your API key. This configuration layout is intended for local use only: do not expose the application to other users or the public internet with credentials in the static directory.

### 3. Prepare the indexed image collection

Search requires the two SQLite databases and their corresponding outfit image files under `static/data/`. If using an existing index, keep the database records and image paths consistent.

To rebuild the collection, use the data preparation modules in the following workflow order: image collection (`Spider.py`), downloading and preprocessing, image captioning and tokenization (`Image2Text.py`), then embedding generation (`Text2Embedding.py`). Use image sources you have permission to collect and use.

### 4. Launch the application

```bash
python app.py
```

Open the local URL printed by the server in your browser. Enter a text query or upload a clothing photo to start searching.
