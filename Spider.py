from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
import json
import re
import os
import requests
from ultralytics import YOLO
import cv2
import numpy as np

class PinterestSpider:
    def __init__(self):
        # Set Chrome options
        chrome_options = Options()
        # Add some options to improve stability
        chrome_options.add_argument("--disable-gpu")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        
        # Initialize WebDriver
        self.driver = webdriver.Chrome(
            service=Service(ChromeDriverManager().install()),
            options=chrome_options)
        self.driver.maximize_window()
        
        # Initialize YOLO model
        # Use YOLO to detect images containing the "person" label
        # and filter out the pictures that only contain the content of clothing outfits
        print("Loading YOLO model...")
        # Use the path of the newly downloaded model file
        model_path = "static/models/yolov8n.pt"
        self.yolo_model = YOLO(model_path)
        print(f"YOLO model loaded successfully from {model_path}")

        
        # Create folders for images
        if not os.path.exists("static/images"):
            os.makedirs("static/images")
            print("Created images folder")
        if not os.path.exists("static/images_no_person"):
            os.makedirs("static/images_no_person")
            print("Created images_no_person folder")
        
    def scroll_to_bottom(self):
        """Scroll to the bottom of the page"""
        self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        
    def extract_image_signatures_from_page_source(self):
        """Extract image signatures from page source"""
        print("Attempting to extract image signatures from page source...")
        page_source = self.driver.page_source
        # Use regular expression to find data-test-image-signature attribute
        pattern = r'data-test-image-signature="([a-f0-9]{32})"'
        matches = re.findall(pattern, page_source)
        if matches:
            print(f"Found {len(matches)} signatures from page source")
            return matches
        return []

    def extract_image_signatures_from_div(self):
        """Try to extract signatures through multiple container/element selectors"""
        selectors = [
            "div.PinCard__imageWrapper",  # Directly try to find all image wrappers
            "div.Yl-.MIw.Hb7",
            "div[data-test-id='pin-grid']",
            "div[data-test-id='search-pins-feed']",
            "div.gridCentered"  # Common grid container used by Pinterest
        ]

        for selector in selectors:
            # 如果是div.PinCard__imageWrapper那就获取图片签名，
            # 如果不是div.PinCard__imageWrapper是其他，
            # 那就先进入div.PinCard__imageWrapper然后再获取图片签名
            try:
                print(f"Trying selector: {selector}")
                elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                if not elements:
                    continue

                print(f"Successfully used selector: {selector}, found {len(elements)} elements")
                all_signatures = []

                # If container elements are found, try to find image wrappers within them
                if selector != "div.PinCard__imageWrapper":
                    for container in elements:
                        try:
                            # image_wrappers 是一组 HTML 元素，通常是 <div> 标签，用于包裹每一张图片的外围结构，并不是图片本身
                            image_wrappers = container.find_elements(By.CSS_SELECTOR, "div.PinCard__imageWrapper")
                            print(f"Found {len(image_wrappers)} image wrappers in container")

                            for wrapper in image_wrappers:
                                if signature := wrapper.get_attribute("data-test-image-signature"):
                                    all_signatures.append(signature)
                        except Exception as e:
                            print(f"Error processing container: {e}")

                    if all_signatures:
                        return all_signatures
                else:
                    # Directly process image wrappers
                    # 这是列表推导式（List Comprehension）的写法，可以简洁地构造一个列表
                    signatures = [
                        wrapper.get_attribute("data-test-image-signature")
                        for wrapper in elements
                        if wrapper.get_attribute("data-test-image-signature")
                    ]
                    # signatures = []
                    # for wrapper in elements:
                    #     signature = wrapper.get_attribute("data-test-image-signature")
                    #     if signature:
                    #         signatures.append(signature)

                    if signatures:
                        return signatures

            except Exception as e:
                print(f"Selector {selector} failed: {e}")
        return []

    def extract_image_signatures_from_img(self):
        """Try to extract signatures from img tag's src/srcset attributes"""
        print("Attempting to extract signatures from image src...")
        img_selectors = [
            "img.hCL.kVc.L4E.MIw",
            "img[srcset*='/236x/']",  # Images containing specific path
            "img[src*='/236x/']",  # Images containing specific path
            "img"  # All images
        ]

        for img_selector in img_selectors:
            try:
                images = self.driver.find_elements(By.CSS_SELECTOR, img_selector)
                print(f"Found {len(images)} images using selector {img_selector}")

                signatures = []
                for img in images:
                    src = img.get_attribute("src") or img.get_attribute("srcset")
                    if not src:
                        continue

                    if "/236x/" in src or "/originals/" in src:
                        # 用户上传的图才是"/236x/"或"/originals/"，广告图不是
                        # Extract signature part from URL
                        parts = src.split("/")
                        for part in parts:
                            if len(part) == 32 and all(c in "0123456789abcdef" for c in part):
                                # 0123456789abcdef小写十六进制字符（代表哈希值）
                                signatures.append(part)
                                break

                if signatures:
                    return signatures

            except Exception as e:
                print(f"Image selector {img_selector} failed: {e}")
        return []


    def extract_image_signatures(self):
        """Extract image signatures"""
        try:
            # First try to extract directly from page source
            signatures_from_source = self.extract_image_signatures_from_page_source()
            if signatures_from_source:
                return signatures_from_source

            # Second try to extract from "div"
            if signatures := self.extract_image_signatures_from_div():
                return signatures

            # Final try to extract from "img"
            if signatures := self.extract_image_signatures_from_img():
                return signatures

            print("Could not find any image signatures")
            return []
        except Exception as e:
            print(f"Error extracting image signatures: {e}")
            return []
    
    def down_img(self, signature):
        """Download image
        
        Args:
            signature: Image signature
        
        Returns:
            bool: Whether download was successful
        """
        try:
            # Ensure images folder exists
            if not os.path.exists("static/images"):
                os.makedirs("static/images")
                print("Created images folder")
            
            # Construct URL
            url = f"https://i.pinimg.com/originals/{signature[:2]}/{signature[2:4]}/{signature[4:6]}/{signature}.jpg"
            
            # Download image
            print(f"Downloading image: {url}")
            response = requests.get(url, timeout=10)   # 设置 timeout=10 秒，避免请求卡住
            
            # Check response status
            # 如果响应成功 (200)，就以二进制写入到本地路径
            if response.status_code == 200:
                # Save image
                file_path = os.path.join("static/images", f"{signature}.jpg")
                with open(file_path, "wb") as f:
                    f.write(response.content)
                print(f"Image saved to: {file_path}")
                return True
            else:
                print(f"Failed to download image, status code: {response.status_code}")
                return False
        except Exception as e:
            print(f"Error downloading image: {e}")
            return False
            
    def detect_person(self, image_path):
        """Detect if there is a person in the image using YOLO
        
        Args:
            image_path: Path to the image file
            
        Returns:
            bool: True if a person is detected, False otherwise
        """
        try:
            # Run YOLO detection
            results = self.yolo_model(image_path)
            
            # Check if 'person' class (class 0 in COCO dataset) is detected
            for result in results:
                # Get the class IDs of detected objects
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                
                # Check if class 0 (person) is in the detected classes
                if 0 in class_ids:  # 0 is the class ID for 'person' in COCO dataset
                    print(f"Person detected in {image_path}")
                    return True
            
            print(f"No person detected in {image_path}")
            return False
        except Exception as e:
            print(f"Error detecting person in image: {e}")
            return True  # Assume there's a person if detection fails (to be safe)
    
    def run(self):
        """Run the spider"""
        try:
            # Visit Pinterest search page
            url = "https://au.pinterest.com/search/pins/?q=outfit%20of%20the%20day%20layout&rs=typed"
            self.driver.get(url)
            
            # Wait for 30 seconds to allow user to login
            print("Waiting 30 seconds for user to login...")
            time.sleep(30)
            
            # Wait for page to load
            try:
                WebDriverWait(self.driver, 10).until(
                    EC.presence_of_element_located((By.TAG_NAME, "img"))
                )
                print("Page loaded, found image elements")
            except Exception as e:
                print(f"Error waiting for page to load: {e}")
                print("Continuing execution, but results may be affected")
            
            # Initialize counters
            success_count = 0
            no_person_count = 0
            # Track processed signatures to avoid duplicates
            if os.path.exists("pinterest_signatures.json"):
                with open("pinterest_signatures.json", "r") as f:
                    processed_signatures = set(json.load(f))
                print(f"Loaded {len(processed_signatures)} processed signatures from file.")
            else:
                processed_signatures = set()
                print("No previous signature file found, starting fresh.")
            
            # Continue scrolling and processing until we have 50 images without people
            for i in range(100):  # Maximum 100 scrolls
                # Extract signatures from current page
                print(f"Extracting signatures from current page (scroll #{i+1})...")
                current_signatures = self.extract_image_signatures()
                
                if current_signatures:
                    print(f"Found {len(current_signatures)} signatures on current page")
                    
                    # Process each signature immediately
                    for sig in current_signatures:
                        # Skip if already processed
                        if sig in processed_signatures:
                            continue
                        
                        processed_signatures.add(sig)
                        
                        # Download the image
                        if self.down_img(sig):
                            success_count += 1
                            
                            # Check if the image contains a person
                            image_path = os.path.join("static/images", f"{sig}.jpg")
                            has_person = self.detect_person(image_path)
                            
                            # If no person is detected, copy to no_person folder
                            if not has_person:
                                no_person_path = os.path.join("static/images_no_person", f"{sig}.jpg")
                                # Copy the file
                                with open(image_path, "rb") as src_file, open(no_person_path, "wb") as dst_file:
                                    dst_file.write(src_file.read())
                                print(f"Image without person saved to: {no_person_path}")
                                no_person_count += 1
                                
                                # Check if we've reached our target
                                if no_person_count >= 50:
                                    print(f"Collected 50 images without people. Stopping.")
                                    break
                
                # Break the loop if we've reached our target
                if no_person_count >= 50:
                    break
                    
                # Scroll down to load more images
                print(f"Scrolling down to load more images...")
                self.scroll_to_bottom()
                time.sleep(3)  # Wait for new images to load
            
            # Save processed signatures to file
            with open("pinterest_signatures.json", "w") as f:
                json.dump(list(processed_signatures), f, indent=4)
            
            print("Image signatures saved to pinterest_signatures.json")
            
            print(f"Image processing complete:")
            print(f"- Downloaded {success_count} images")
            print(f"- Found {no_person_count} images without people")
            
        except Exception as e:
            print(f"An error occurred: {e}")
        finally:
            # Close browser
            input("Press Enter to close the browser...")  # Added this line to view results
            self.driver.quit()

if __name__ == "__main__":
    spider = PinterestSpider()
    spider.run()