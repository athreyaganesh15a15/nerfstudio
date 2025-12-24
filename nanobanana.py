import os
import json
import math
import time
import shutil
import numpy as np
from pathlib import Path
from PIL import Image
import io
import random
import glob
import re
import hashlib
# Install: pip install google-genai
from google import genai
from google.genai import types
# === CONFIG ===
# Saves the cache next to the script file, so it persists across different datasets
GLOBAL_CACHE_PATH = Path(__file__).parent / "nanobanana_global_cache.json"

class Colors:
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    RESET = "\033[0m"

def hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def compute_dataset_signature(dataset_path, ref_paths):
    """
    Computes a stable signature for:
    - transforms.json
    - reference image files
    """
    h = hashlib.sha256()

    # transforms.json content
    transforms_path = dataset_path / "transforms.json"
    h.update(hash_file(transforms_path).encode())

    # reference images (sorted for stability)
    for p in sorted(ref_paths):
        stat = p.stat()
        h.update(str(p.name).encode())
        h.update(str(stat.st_size).encode())
        h.update(str(stat.st_mtime).encode())

    return h.hexdigest()



def extract_text(response):
    texts = []
    for part in response.parts:
        if part.text:
            texts.append(part.text)
    return "\n".join(texts)

class GeminiImageGenerator:
    def __init__(self, api_key=None):
        if api_key is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY environment variable not set")
        self.client = genai.Client(api_key=api_key)
        print(f"[Gemini] Client Initialized.")

    def _load_images_as_parts(self, image_paths, max_dim=1024):
        """Helper to load and resize images for API calls."""
        parts = []
        for ref_path in image_paths:
            try:
                ref = Image.open(ref_path).convert("RGB")
                if max(ref.size) > max_dim:
                    ratio = max_dim / max(ref.size)
                    new_size = tuple(int(dim * ratio) for dim in ref.size)
                    ref = ref.resize(new_size, Image.LANCZOS)
                buffer = io.BytesIO()
                ref.save(buffer, format="PNG")
                parts.append(
                    types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/png")
                )
            except Exception as e:
                print(f"{Colors.YELLOW}  ⚠ Warning: Could not load reference {ref_path}: {e}{Colors.RESET}")
        return parts

    def _pil_to_part(self, pil_image):
        if not isinstance(pil_image, Image.Image):
            raise TypeError(f"_pil_to_part expected PIL.Image, got {type(pil_image)}")

        buffer = io.BytesIO()
        pil_image.save(buffer, format="PNG")
        return types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/png")

    # === PHASE 1: The "Analyzer" Agent ===
    def generate_object_description(self, reference_img_paths):
        print(f"\n{Colors.CYAN}--- Phase 1: Auto-Analyzing Object... ---{Colors.RESET}")
        print("Asking Gemini to create a detailed, rigid description of the object...")
        
        image_parts = self._load_images_as_parts(reference_img_paths)
        if not image_parts: return None

        analysis_prompt = """Analyze these reference images and provide an extremely detailed, objective description of the physical object depicted for the purpose of a 3D reconstruction. 
        
Focus strictly on:
1.  **Physical Attributes:** Exact colors of all parts, specific materials, textures, and any decals or markings.
2.  **FROZEN STATE:** Describe the precise configuration of any moving parts as if time is frozen. Emphasize that this state is static.
3.  **Exclusions:** Do NOT describe the background, lighting, or shadows. Describe ONLY the object itself as a rigid entity."""

        try:
            response = self.client.models.generate_content(
                model="gemini-2.0-flash", # Updated to 2.0 Flash for better speed/logic
                contents=image_parts + [analysis_prompt]
            )
            description = extract_text(response).strip()
            print(f"{Colors.GREEN}✓ Description generated successfully!{Colors.RESET}")
            print(f"{Colors.YELLOW}Gemini's Description:{Colors.RESET}\n\"_{description}_\"\n")
            return description
        except Exception as e:
            print(f"{Colors.RED}Error generating description: {e}{Colors.RESET}")
            return None

    # === PHASE 2: The "Validator" Agent (NEW) ===
    # === PHASE 2: The "Validator" Agent ===
    def validate_generated_image(self, generated_img, reference_parts, description):
        """
        Compares the generated image against reference parts.
        Returns: (score [int], reason [str])
        """
        # Convert generated PIL image to API part
        gen_part = self._pil_to_part(generated_img)

        validation_prompt = f"""You are a strict Quality Assurance AI for 3D reconstruction.
        
        Input:
        1. Reference Images (The ground truth object).
        2. Object Description: {description}
        3. A Generated Candidate Image (The last image in the list).

        Task: Compare the Candidate Image to the Reference Images.
        Rate the Candidate on a scale of 1 to 10 based on these STRICT criteria:
        
        - **Identity (Critical):** Is it the exact same object? (Same markings, same colors, same shape).
        - **Rigidity:** Are the moving parts in the exact same position as the reference?
        - **Consistency:** Does the texture and lighting match the dataset style?
        
        Output strictly in JSON format:
        {{
            "score": <int 1-10>,
            "reason": "<short explanation>"
        }}
        """

        try:
            # We send references first, then the generated image, then prompt
            response = self.client.models.generate_content(
                model="gemini-2.0-flash",
                contents=(
                    reference_parts
                    # FIX: Use keyword argument 'text=' to avoid positional arg error
                    + [types.Part.from_text(text="Candidate image below")]
                    + [gen_part]
                    + [types.Part.from_text(text=validation_prompt)]
                ),
                config=types.GenerateContentConfig(response_mime_type="application/json")
            )
            
            match = re.search(r"\{.*\}", extract_text(response), re.S)
            if not match:
                print(f"{Colors.YELLOW}Validation returned invalid JSON.{Colors.RESET}")
                return 0, "Invalid JSON response"

            result = json.loads(match.group())
            return int(result.get("score", 0)), result.get("reason", "No reason provided")
            
        except Exception as e:
            print(f"{Colors.RED} Validation Error: {e}{Colors.RESET}")
            # Return 0 so we don't save bad images when validation breaks
            return 0, "Validation failed (error)"

    # === PHASE 3: The "Generator" Agent ===
    def generate_image(self, target_vec, save_path, image_parts, auto_description, radius=4.0):
        x, y, z = target_vec
        elev = math.degrees(math.asin(np.clip(z, -1, 1)))
        azim = math.degrees(math.atan2(y, x))
        print(f"  → Target: Azimuth: {azim:.1f}°, Elevation: {elev:.1f}°")

        prompt = f"""You are a precise 3D View Synthesis Engine.
        
INPUT CONTEXT:
1. Object Description: {auto_description}
2. Reference Images: These are the CLOSEST existing views to the target angle. Use them to infer texture and geometry.

TASK:
Generate a NEW view of this object from the specific target angle defined below.

TARGET PARAMETERS:
- Azimuth: {azim:.1f}°
- Elevation: {elev:.1f}°
- Radius: {radius:.1f}

STRICT CONSTRAINTS (CRITICAL FOR NERF):
1. **Geometry:** The object is RIGID. Do not bend or warp parts.
2. **Lighting:** Maintain global illumination consistent with the references. Do not add new light sources.
3. **Background:** Use a solid, neutral background (or match the reference background exactly) to prevent artifacting.
4. **Framing:** The object must be centered.

Output the raw pixel data for this view."""

        max_retries = 3
        min_score = 7
        
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model="gemini-2.5-flash-image", 
                    contents=image_parts + [prompt],
                    config=types.GenerateContentConfig(
                        temperature=0.3,
                        # FIX: Force the model to output an image, preventing text refusals
                        response_modalities=["IMAGE"], 
                    ),
                )
                
                found_image = False
                for part in response.parts:
                    # FIX: Read inline_data directly
                    if part.inline_data and part.inline_data.data:
                        try:
                            image = Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
                            found_image = True
                            
                            # === VALIDATION STEP ===
                            print(f"  ...Validating (Attempt {attempt+1})...", end="\r")
                            score, reason = self.validate_generated_image(image, image_parts, auto_description)
                            
                            if score >= min_score:
                                print(f"{Colors.GREEN}  ✓ Quality Pass (Score: {score}/10). Saved.{Colors.RESET}")
                                image.save(save_path)
                                return True
                            else:
                                print(f"{Colors.YELLOW}  REJECTED (Score: {score}/10): {reason}{Colors.RESET}")
                                print(f"  Retrying...")
                        except Exception as img_err:
                            print(f"{Colors.RED}  ⚠ Error processing image bytes: {img_err}{Colors.RESET}")
                            
                if not found_image:
                    # Check if text was returned instead (refusal)
                    text_parts = [p.text for p in response.parts if p.text]
                    if text_parts:
                         print(f"{Colors.YELLOW}  Note: Model returned text: {''.join(text_parts)[:100]}...{Colors.RESET}")
                    print(f"{Colors.RED}  ✗ No image in response.{Colors.RESET}")

            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    print(f"{Colors.YELLOW}  ⚠ Rate Limit. Sleeping 60s...{Colors.RESET}")
                    time.sleep(60)
                else:
                    print(f"{Colors.RED}  ✗ Error: {e}{Colors.RESET}")
                    time.sleep(2)
        
        print(f"{Colors.RED}  ✗ Failed to generate valid image after {max_retries} attempts.{Colors.RESET}")
        return False

# ==========================================
#       MATH AGENT
# ==========================================
class MathAgent:
    @staticmethod
    def fibonacci_sphere(samples=100):
        points = []
        phi = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(samples):
            z = 1 - (i / float(samples - 1)) * 2
            radius = math.sqrt(1 - z * z)
            theta = phi * i
            x = math.cos(theta) * radius
            y = math.sin(theta) * radius
            points.append(np.array([x, y, z]))
        return points

    @staticmethod
    def get_nearest_references(target_vec, json_data, dataset_path, k=3):
        candidates = []
        target_vec = np.array(target_vec)
        if np.linalg.norm(target_vec) == 0: return []
        target_norm = target_vec / np.linalg.norm(target_vec)
        
        # Debug flag to print paths only on the first failure
        first_failure = True
        
        for frame in json_data.get('frames', []):
            try:
                # 1. Calc Similarity
                mat = np.array(frame['transform_matrix'])
                pos = mat[:3, 3]
                if np.linalg.norm(pos) == 0: continue
                pos_norm = pos / np.linalg.norm(pos)
                similarity = np.dot(target_norm, pos_norm)
                
                # 2. Robust Path Finding
                raw_path = frame['file_path']  # e.g., "./train/r_0"
                clean_name = Path(raw_path).name # e.g., "r_0"
                
                # We will check these folders
                base_folders = [
                    dataset_path / Path(raw_path).parent,  # Exact folder from JSON
                    dataset_path / "images",               # Force "images" folder
                    dataset_path / "train",                # Common NeRF folder
                    dataset_path                           # Root
                ]
                
                # We will check these extensions
                extensions = ["", ".png", ".jpg", ".jpeg", ".PNG"]
                
                valid_path = None
                checked_paths = [] # For debugging
                
                # Nested loop to find the file
                for folder in base_folders:
                    if valid_path: break
                    for ext in extensions:
                        # Construct candidate: folder / filename + ext
                        # e.g. dataset/train/r_0.png
                        p = (folder / clean_name).with_suffix(ext)
                        if p.exists():
                            valid_path = p
                            break
                        checked_paths.append(str(p))
                
                if valid_path:
                    candidates.append((similarity, valid_path))
                elif first_failure:
                    # Only print this debug info once to avoid console spam
                    print(f"{Colors.YELLOW}  [Debug] Could not find file for: {raw_path}{Colors.RESET}")
                    print(f"  Sample checked paths: {checked_paths[:3]} ...")
                    first_failure = False

            except Exception:
                continue

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [c[1] for c in candidates[:k]]
    
    @staticmethod
    def find_blind_spots(json_path, target_total):
        with open(json_path, 'r') as f:
            data = json.load(f)
        existing_vecs = []
        for frame in data.get('frames', []):
            try:
                mat = np.array(frame['transform_matrix'])
                pos = mat[:3, 3]
                norm = np.linalg.norm(pos)
                if norm > 0: existing_vecs.append(pos / norm)
            except: pass

        ideal_points = MathAgent.fibonacci_sphere(samples=target_total)
        missing = []
        threshold = 2.0 / math.sqrt(target_total)
        
        for ideal in ideal_points:
            covered = False
            for exist in existing_vecs:
                if np.linalg.norm(ideal - exist) < threshold:
                    covered = True
                    break
            if not covered:
                missing.append(ideal)
        return missing, data

# Place this constant near the top of your file (after imports)
GLOBAL_CACHE_PATH = Path(__file__).parent / "nanobanana_global_cache.json"

def main():
    print(f"{Colors.GREEN}=== NanoBanana Densifier (Global Cache - Desc Only) ==={Colors.RESET}")
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print(f"{Colors.RED}Error: GEMINI_API_KEY environment variable not set{Colors.RESET}")
        return
    
    # Initialize generator
    gen = GeminiImageGenerator(api_key=api_key) 

    # 1. Get Dataset Info & Unique ID
    path_str = input("Enter dataset path: ").strip().replace('"', '')
    dataset_path = Path(path_str).resolve()
    dataset_id = str(dataset_path) # Unique Key
    
    json_path = dataset_path / "transforms.json"
    images_folder = dataset_path / "images"

    if not json_path.exists():
        print(f"{Colors.RED}Error: transforms.json not found.{Colors.RESET}")
        return

    with open(json_path, 'r') as f:
        current_data = json.load(f)
    print(f"Current Dataset: {len(current_data['frames'])} images.")

    # 2. Auto-Densify Targets
    target_str = input(f"Target Count (default {len(current_data['frames']) + 20}): ").strip()
    target_count = int(target_str) if target_str else len(current_data['frames']) + 20
    
    missing_vectors, _ = MathAgent.find_blind_spots(json_path, target_count)
    print(f"Identified {len(missing_vectors)} blind spots.")
    
    if len(missing_vectors) == 0: 
        print(f"{Colors.GREEN}No blind spots found!{Colors.RESET}")
        return

    # 3. Reference Selection (ALWAYS runs now)
    print(f"\n{Colors.CYAN}--- Reference Selection ---{Colors.RESET}")
    ref_count_input = input(f"How many random reference images to use? (default 3): ").strip()
    num_refs = int(ref_count_input) if ref_count_input.isdigit() else 3
    
    valid_images = list(images_folder.glob("r_*.png")) or list(images_folder.glob("*.png"))
    if not valid_images:
        print(f"{Colors.RED}Error: No images found in {images_folder}{Colors.RESET}")
        return
    
    valid_images.sort()
    ref_paths = random.sample(valid_images, min(num_refs, len(valid_images)))
    print(f"Selected {len(ref_paths)} images for context.")

    # 4. Load/Generate Description
    auto_description = None
    
    # Load Cache
    global_cache = {}
    if GLOBAL_CACHE_PATH.exists():
        try:
            with open(GLOBAL_CACHE_PATH, 'r') as f:
                global_cache = json.load(f)
        except: global_cache = {}

    # Check Cache for Description ONLY
    if dataset_id in global_cache:
        print(f"{Colors.GREEN}✓ Found cached description.{Colors.RESET}")
        auto_description = global_cache[dataset_id].get("description")
    
    # Generate if missing
    if not auto_description:
        auto_description = gen.generate_object_description(ref_paths)
        if not auto_description: return 

        # Save ONLY description to cache
        global_cache[dataset_id] = {
            "description": auto_description,
            "last_updated": time.time()
        }
        try:
            with open(GLOBAL_CACHE_PATH, 'w') as f:
                json.dump(global_cache, f, indent=4)
            print(f"{Colors.GREEN}✓ Saved description to global cache.{Colors.RESET}")
        except Exception as e:
            print(f"{Colors.RED}⚠ Failed to save cache: {e}{Colors.RESET}")

    print(f"\nDescription: {auto_description[:100]}...")
    confirm = input(f"Proceed with generating {len(missing_vectors)} views? (y/n): ").lower()
    if confirm != 'y': return

    # === PHASE 2: GENERATION LOOP ===
    print(f"\n{Colors.CYAN}--- Phase 2: Generating Views (Smart Context) ---{Colors.RESET}")
    print(f"{Colors.MAGENTA}Saving images to: {images_folder}{Colors.RESET}")
    
    # 1. Setup Radius
    radius = 4.0
    if len(current_data['frames']) > 0:
        mat = np.array(current_data['frames'][0]['transform_matrix'])
        radius = np.linalg.norm(mat[:3, 3])

    shutil.copy(json_path, str(json_path) + ".bak")
    
    # FIX: Initialize this BEFORE the loop/try block
    success_count = 0 
    
    try:
        for i, vec in enumerate(missing_vectors):
            # Clean vector for display
            vec_str = f"[{vec[0]:.2f}, {vec[1]:.2f}]"
            print(f"[{i+1}/{len(missing_vectors)}] Target: {vec_str}...", end="\r")
            
            # 1. FIND NEAREST NEIGHBORS
            nearest_paths = MathAgent.get_nearest_references(vec, current_data, dataset_path, k=3)
            
            if not nearest_paths:
                # If this prints, the [Debug] in MathAgent will tell you why
                print(f"\n{Colors.YELLOW}  Skipping: No valid neighbors found for this vector.{Colors.RESET}")
                continue

            # 2. LOAD ONLY THOSE NEIGHBORS
            context_parts = gen._load_images_as_parts(nearest_paths)
            
            fname = f"gen_gemini_{int(time.time())}_{i}.png"
            fpath = images_folder / fname
            
            # 3. GENERATE
            if gen.generate_image(vec, fpath, context_parts, auto_description, radius):
                # Calculate Matrix
                pos = vec * radius
                forward = -pos / np.linalg.norm(pos)
                world_up = np.array([0, 0, 1])
                right = np.cross(forward, world_up)
                if np.linalg.norm(right) < 1e-6: right = np.array([1, 0, 0])
                right = right / np.linalg.norm(right)
                up = np.cross(right, forward)
                
                matrix = np.eye(4)
                matrix[:3, 0] = right
                matrix[:3, 1] = up
                matrix[:3, 2] = -forward 
                matrix[:3, 3] = pos
                
                new_frame = {
                    "file_path": f"images/{fname}",
                    "transform_matrix": matrix.tolist()
                }
                
                # RELOAD JSON to ensure next iteration sees the new image if needed
                with open(json_path, 'r') as f:
                    data_now = json.load(f)
                data_now['frames'].append(new_frame)
                with open(json_path, 'w') as f:
                    json.dump(data_now, f, indent=4)
                
                # Update current_data in memory for neighbor finding
                current_data = data_now 
                    
                success_count += 1
                print(f"{Colors.GREEN}  ✓ Success{Colors.RESET}")
            else:
                print(f"  ✗ Failed")
                
            time.sleep(1) 

    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}Script interrupted by user.{Colors.RESET}")
    
    # This will now work because success_count is defined at the top
    print(f"\n{Colors.GREEN}Done! Total added: {success_count}/{len(missing_vectors)}{Colors.RESET}")

if __name__ == "__main__":
    main()