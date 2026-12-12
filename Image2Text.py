import json
import base64
from openai import OpenAI
import os
import sqlite3
import re
from pathlib import Path

def get_config():
    with open("static/config.json", "r") as f:
        config = json.load(f)
    return config

def get_image_desc(api_key, image_path):
    """
    Call OpenAI's GPT-4o model to get image description
    :param image_path: Image path
    :return: Image description
    """
    # Create OpenAI client
    client = OpenAI(api_key=api_key)
    
    # Read prompt
    with open("static/prompts/Image2TextPrompt.txt", "r") as f:
        prompt = f.read()
    
    # Encode image to base64 format
    # 读取本地图片二进制内容
    # 使用Base64编码转成字符串，方便传输到OpenAI的API接口
    def encode_image(image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    # Get base64 encoding of the image
    base64_image = encode_image(image_path)
    
    # Build request message
    # 按OpenAI多模态API要求，构造一个包含文本和图片信息的“消息”列表
    # content是一个列表：第一个是文本提示，第二个是base64格式的图片URL（符合接口规范）
    # Base64编码 是一种把二进制数据（图片、音频、文件等）转换成文本字符串的方式。
    # 这样就可以把图片“包装”成字符串格式，方便通过网络协议传输。
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    }
                }
            ]
        }
    ]
    
    # Call OpenAI API
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        max_tokens=1000
    )
    
    # Return the generated description text
    return response.choices[0].message.content

def image_desc_to_sqlite(api_key):
    """Store image description, image path and image token to sqlite"""
    # For each image in selected_images, call get_image_desc function to get image description,
    # tokenize it and  store them in sqlite database with table structure ID, image_path, image_desc, image_token
    # Where ID is auto-increment primary key, image_path is the image path, image_desc is the image description

    # Get path of selected_images directory
    selected_images_dir = 'static/data/selected_images'
    
    # Ensure data directory exists
    data_dir = 'static/data'
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    # Create or connect to SQLite database
    db_path = os.path.join(data_dir, config["Text_DB_Name"])
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()   # 创建一个 cursor 对象，才能对数据库进行实际操作（执行 SQL 语句、读取数据等）。
    
    # Create table (if not exists)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS image_descriptions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        image_path TEXT NOT NULL,
        image_desc TEXT NOT NULL,
        image_token TEXT NOT NULL
    )
    ''')
    
    # Traverse all images in selected_images directory
    for filename in os.listdir(selected_images_dir):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.gif')):   # 只处理 .jpg/.jpeg/.png/.gif 文件
            # Build complete path of the image
            image_path = os.path.join(selected_images_dir, filename)
            
            try:
                # Call get_image_desc function to get image description
                image_desc = get_image_desc(api_key, image_path)
                # Tokenize the image description
                cleaned_desc  = re.sub(r'[^\w\s]', '', image_desc)  # 去掉标点
                image_token = cleaned_desc.lower().split()   # 分词
                image_token = ' '.join(image_token)   # 变成字符串

                # Store image path and description in database
                cursor.execute(
                    'INSERT INTO image_descriptions (image_path, image_desc, image_token) VALUES (?, ?, ?)',
                    (image_path, image_desc, image_token)
                )
                
                print(f"Processed image: {filename}")
                
            except Exception as e:
                print(f"Error processing image {filename}: {str(e)}")
    
    # Commit transaction and close connection
    conn.commit()
    conn.close()
    
    print("All images processed, data stored in database.")
    return db_path

if __name__ == "__main__":
    config = get_config()
    image_desc_to_sqlite(config["OPENAI_API_KEY"])