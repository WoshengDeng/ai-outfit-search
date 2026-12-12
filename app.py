import os
import sqlite3
import numpy as np
import json
import pickle
import re
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity
from Image2Text import get_image_desc
from Text2Embedding import text_to_embedding, get_text_db_connection, get_embedding_db_connection
from openai import OpenAI
import os

app = Flask(__name__)
# Configure file upload
# 配置上传路径
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Limit upload file size to 16MB

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load configuration
def get_config():
    with open("static/config.json", "r") as f:
        config = json.load(f)
    return config

config = get_config()


def allowed_file(filename):
    """
    Check if the file has an allowed extension.

    Returns:
        bool: True if the file extension is allowed, False otherwise.
    """
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def bm25_search(query, top_k=2):
    """Use BM25 retrieval"""
    # 获取数据库连接并提取数据
    conn = get_text_db_connection()
    cursor = conn.cursor()
    # Get all image descriptions
    cursor.execute('SELECT id, image_path, image_desc, image_token FROM image_descriptions')
    rows = cursor.fetchall()
    
    if not rows:
        conn.close()
        return []
    
    # Extract text token and corresponding IDs
    tokenized_corpus = [row['image_token'].split() for row in rows]
    ids = [row['id'] for row in rows]

    # Create BM25 model
    # 使用 rank_bm25 库中的 BM25Okapi 构造一个 BM25 检索模型
    bm25 = BM25Okapi(tokenized_corpus)   # tokenized_corpus 是所有描述的词袋列表
    
    # Tokenize query 对用户查询进行处理
    query = re.sub(r'[^\w\s]', '', query)
    tokenized_query = query.lower().split()
    
    # Get similarity scores
    scores = bm25.get_scores(tokenized_query)
    
    # Get top_k results with the highest scores
    top_indices = np.argsort(scores)[-top_k:][::-1]  # 找到得分最高的前 top_k 个索引，按分数从高到低排序
    
    # Get corresponding image information
    results = []
    for idx in top_indices:
        cursor.execute('SELECT id, image_path, image_desc FROM image_descriptions WHERE id = ?', (ids[idx],))
        row = cursor.fetchone()
        if row:
            results.append(dict(row))  # 转换为字典

    conn.close()
    return results


def vector_search(query, api_key, top_k=2):
    """Use Vector search"""
    from Text2Embedding import get_embedding_from_db
    
    conn = get_text_db_connection()
    cursor = conn.cursor()
    
    # Get vector representation of query text 获取用户查询的嵌入向量
    query_embedding = text_to_embedding(api_key, query)
    
    # Get all image descriptions
    cursor.execute('SELECT id, image_path, image_desc FROM image_descriptions')
    rows = cursor.fetchall()
    
    if not rows:
        conn.close()
        return []
    
    # Calculate similarity and sort
    results = []
    for row in rows:
        # Try to get vector from database
        desc_embedding = get_embedding_from_db(row['id'])
        
        # Calculate cosine similarity
        similarity = cosine_similarity([query_embedding], [desc_embedding])[0][0]
        
        results.append({
            'id': row['id'],
            'image_path': row['image_path'],
            'image_desc': row['image_desc'],
            'similarity': similarity
        })
    
    # Sort by similarity and get top_k results
    results.sort(key=lambda x: x['similarity'], reverse=True)
    top_results = results[:top_k]
    
    conn.close()
    return top_results

def generate_recommendation(api_key, image_desc, query):
    """Generate recommendation reason by RAG (Retrieval-Augmented Generation)"""

    client = OpenAI(api_key=api_key)
    
    # Read recommendation prompt template
    prompt_path = os.path.join('static', 'prompts', 'RecommendationPrompt.txt')
    with open(prompt_path, 'r', encoding='utf-8') as f:
        prompt_template = f.read()
    
    # Replace placeholders
    prompt = prompt_template.replace('{query}', query).replace('{img_desc}', image_desc)
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=100
    )
    
    return response.choices[0].message.content

# Route: homepage
@app.route('/')
def index():
    return render_template('index.html')

# Route: text search
@app.route('/search', methods=['POST'])
def search():
    # 接收查询请求
    query = request.form.get('query', '')   # 如果表单中没有 query 字段，默认设为空字符串
    
    if not query:
        # 如果用户没有输入内容，则返回错误 JSON，HTTP 状态码 400（Bad Request）
        return jsonify({'error': 'No query provided'}), 400
    
    api_key = config['OPENAI_API_KEY']
    
    # Use BM25 for retrieval
    bm25_results = bm25_search(query)
    
    # Use vector search
    vector_results = vector_search(query, api_key)
    
    # Merge results (deduplicate)
    all_results = []
    seen_ids = set()  # 这是一个set

    # 合并并去重结果
    for result in bm25_results + vector_results:
        if result['id'] not in seen_ids:
            # Generate recommendation reason
            recommendation = generate_recommendation(api_key, result['image_desc'], query)
            result['recommendation'] = recommendation
            all_results.append(result)
            seen_ids.add(result['id'])
    # json包含id，image_path，image_desc，recommendation
    print(all_results)
    return jsonify({'results': all_results})

# Route: image upload and search
# 处理用户上传图片并生成图像描述（但不进行搜索）
@app.route('/upload', methods=['POST'])
def upload_file():
    # Check if file exists
    # 检查请求中是否有名为 file 的字段，如果没有，返回错误信息，HTTP 状态码 400（Bad Request）
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    
    # Check filename
    # 从请求中提取文件，若文件名为空（即用户未选择文件），也返回错误
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    # Check file type
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)  # secure_filename：防止用户上传恶意文件名（比如包含 ../）
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)   # 保存上传的文件到指定目录
        
        # Get image description
        api_key = config['OPENAI_API_KEY']
        image_desc = get_image_desc(api_key, file_path)
        
        # Only return the image path and description, without searching
        return jsonify({
            'uploaded_image': file_path,
            'image_desc': image_desc
        })
    
    return jsonify({'error': 'File type not allowed'}), 400

@app.route('/search_by_image', methods=['POST'])
def search_by_image():
    # 接收前端传来的图像描述
    data = request.json
    
    if not data or 'image_desc' not in data:
        return jsonify({'error': 'No image description provided'}), 400
    
    image_desc = data['image_desc']
    api_key = config['OPENAI_API_KEY']
    
    # Search using image description
    bm25_results = bm25_search(image_desc)
    vector_results = vector_search(image_desc, api_key)
    
    # Merge results (deduplicate)
    all_results = []
    seen_ids = set()
    
    for result in bm25_results + vector_results:
        if result['id'] not in seen_ids:
            # Generate recommendation reason
            recommendation = generate_recommendation(api_key, result['image_desc'], image_desc)
            result['recommendation'] = recommendation
            all_results.append(result)
            seen_ids.add(result['id'])
    
    return jsonify({
        'image_desc': image_desc,
        'results': all_results
    })

# Ensure vector embedding table exists
def init_embeddings():
    from Text2Embedding import ensure_embedding_table
    ensure_embedding_table()
    print("Vector embedding table initialization completed")

if __name__ == '__main__':
    # Ensure vector embedding table exists before starting the application
    init_embeddings()
    app.run(debug=True)