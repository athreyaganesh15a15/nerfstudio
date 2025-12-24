import subprocess
import os
import sys
import shutil
import time
from pathlib import Path

# Enables ANSI escape codes for Colors on Windows 10/11
os.system('color')

class Colors:
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    RESET = "\033[0m"

def run_command(command):
    """Runs a shell command and handles errors."""
    print(f"\n{Colors.BLUE}[RUNNING] {command}{Colors.RESET}")
    try:
        subprocess.check_call(command, shell=True)
    except subprocess.CalledProcessError:
        print(f"\n{Colors.RED}[ERROR] The command failed.{Colors.RESET}")
        print("Common fixes:")
        print("1. Ensure 'conda activate nerfstudio' is active.")
        print("2. If processing video, ensure path has NO SPACES.")
    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}[STOPPED] Process interrupted by user.{Colors.RESET}")

def check_tool_availability(tool_name):
    return shutil.which(tool_name) is not None

def manual_tool_path_entry(tool_name, exe_name):
    print(f"\n{Colors.YELLOW}[WARNING] {tool_name} not found in system PATH.{Colors.RESET}")
    print(f"Please enter the path to the folder containing {exe_name}.")
    path_str = input(f"{Colors.CYAN}Path (or Press Enter to try anyway): {Colors.RESET}").strip().replace('"', '')
    
    if not path_str: return False

    path_obj = Path(path_str)
    if path_obj.is_file():
        tool_dir = str(path_obj.parent)
    elif path_obj.is_dir():
        tool_dir = str(path_obj)
    else:
        return False

    if os.path.exists(tool_dir):
        os.environ["PATH"] += os.pathsep + tool_dir
        print(f"{Colors.GREEN}Temporarily added {tool_dir} to PATH.{Colors.RESET}")
        return True
    return False

def check_for_transforms(path):
    """Checks for any transforms*.json file in the given path."""
    if not path.exists(): return False
    if (path / "transforms.json").exists(): return True
    if (path / "transforms_train.json").exists(): return True
    return False

def count_images(path):
    if not path.is_dir(): return 0
    exts = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}
    return sum(1 for f in path.iterdir() if f.suffix.lower() in exts)

def process_custom_data():
    print(f"{Colors.YELLOW}\n--- Processing Custom Data ---{Colors.RESET}")
    
    # Check for spaces in current path (bad for FFmpeg)
    current_path = os.getcwd()
    if " " in current_path:
        print(f"{Colors.RED}[WARNING] Your project folder has spaces in it:{Colors.RESET}")
        print(f"{Colors.RED}'{current_path}'{Colors.RESET}")
        print(f"{Colors.RED}This often breaks FFmpeg/COLMAP. Please move this script to 'C:\\nerf_project' or similar.{Colors.RESET}")
        input("Press Enter to acknowledge and try anyway...")
    
    input_str = input(f"{Colors.CYAN}Enter path to video/images: {Colors.RESET}").strip().replace('"', '')
    input_path = Path(input_str).resolve() 

    if not input_path.exists():
        print(f"{Colors.RED}Error: Path not found.{Colors.RESET}")
        input("Press Enter to continue...")
        return None

    # Smart detection check
    candidates = []
    for p in [input_path, input_path.parent, input_path.parent.parent]:
        if check_for_transforms(p):
            candidates.append(p)
    candidates = list(dict.fromkeys(candidates))

    if candidates:
        print(f"\n{Colors.GREEN}[INFO] Found existing dataset configuration(s):{Colors.RESET}")
        for i, p in enumerate(candidates):
            print(f"{i+1}. Use found dataset: {p}")
        print(f"{len(candidates)+1}. Ignore and Continue Processing")
        
        sel = input(f"{Colors.YELLOW}Select an option: {Colors.RESET}").strip()
        try:
            idx = int(sel) - 1
            if 0 <= idx < len(candidates):
                train_model(candidates[idx])
                return None
        except:
            pass

    project_name = input(f"{Colors.CYAN}Enter a name for your project (No spaces): {Colors.RESET}").strip() or "custom_project"
    
    output_path = (Path("data") / "custom" / project_name).resolve()

    if input_path.is_file():
        data_type = "video"
    elif input_path.is_dir():
        data_type = "images"
        count = count_images(input_path)
        if count == 0:
            print(f"{Colors.RED}[ERROR] No images found in {input_path}{Colors.RESET}")
            input("Press Enter to continue...")
            return None
        print(f"{Colors.BLUE}Found {count} images.{Colors.RESET}")
    else:
        return None

    # --- Tool Checks ---
    if not check_tool_availability("colmap"):
        if not manual_tool_path_entry("COLMAP", "colmap.bat"):
            print(f"{Colors.RED}COLMAP missing.{Colors.RESET}")
            input("Press Enter to continue...")
            return None
            
    # Need ffmpeg for video
    if data_type == "video" and not check_tool_availability("ffmpeg"):
        if not manual_tool_path_entry("FFmpeg", "ffmpeg.exe"):
            print(f"{Colors.RED}FFmpeg missing.{Colors.RESET}")
            return None

    extra_flags = ""
    
    # --- Video Options ---
    if data_type == "video":
        print(f"\n{Colors.GREEN}Select Quality/Downscale:{Colors.RESET}")
        print("1. High (Original Resolution)")
        print("2. Medium (1/2 Resolution) - Recommended")
        print("3. Low (1/4 Resolution)")
        qual_choice = input(f"{Colors.CYAN}Choice (default 2): {Colors.RESET}").strip()
        
        downscale_factor = 2 
        if qual_choice == '1': downscale_factor = 1
        elif qual_choice == '3': downscale_factor = 4
        
        extra_flags += f" --downscale-factor {downscale_factor}"
    
    # --- Image Options (Fixed for Pre-named Images) ---
    else:
        print(f"\n{Colors.YELLOW}--- Processing Options ---{Colors.RESET}")
        print("Since your images are already named 'frame_xxxxx.png', we should SKIP resizing.")
        print("This prevents FFmpeg errors and keeps your original quality.")
        
        # Default to Yes ('y') now
        skip_ffmpeg = input(f"{Colors.CYAN}Skip resizing/FFmpeg? (y/n, default y): {Colors.RESET}").strip().lower() or 'y'
        
        if skip_ffmpeg == 'y':
            extra_flags += " --skip-image-processing"
            print(f"{Colors.GREEN}Skipping FFmpeg (Keeping original names). Running COLMAP only.{Colors.RESET}")

    print(f"{Colors.YELLOW}Output Path: {output_path}{Colors.RESET}")
    
    process_cmd = f"ns-process-data {data_type} --data \"{input_path}\" --output-dir \"{output_path}\"{extra_flags}"
    run_command(process_cmd)
    
    return output_path

def find_available_datasets():
    data_root = Path("data")
    if not data_root.exists(): return []
    found = []
    for root, dirs, files in os.walk(data_root):
        depth = Path(root).relative_to(data_root).parts
        if len(depth) > 2: continue
        if any(f.startswith("transforms") and f.endswith(".json") for f in files):
            found.append(Path(root))
    return found

def train_menu():
    print(f"{Colors.GREEN}\n--- Select Dataset to Train ---{Colors.RESET}")
    datasets = find_available_datasets()
    
    if not datasets:
        print(f"{Colors.YELLOW}No datasets found in 'data/' folder.{Colors.RESET}")
        path_str = input(f"{Colors.CYAN}Enter path manually: {Colors.RESET}").strip().replace('"', '')
        if path_str: train_model(Path(path_str))
        return

    print("Available Datasets:")
    for i, p in enumerate(datasets):
        try:
            rel_path = p.relative_to(Path.cwd())
        except ValueError:
            rel_path = p
        print(f"{i+1}. {rel_path}")
    
    print(f"{len(datasets)+1}. Enter path manually")
    print(f"b. Back")
    
    sel = input(f"\n{Colors.CYAN}Select number: {Colors.RESET}").strip()
    if sel.lower() == 'b': return

    try:
        idx = int(sel) - 1
        if 0 <= idx < len(datasets):
            train_model(datasets[idx])
        elif idx == len(datasets):
            path_str = input(f"{Colors.CYAN}Enter path: {Colors.RESET}").strip().replace('"', '')
            train_model(Path(path_str))
    except:
        pass

def train_model(data_path):
    if not data_path.exists():
        print(f"{Colors.RED}Path does not exist.{Colors.RESET}")
        input("Press Enter to continue...")
        return

    if data_path.is_file():
        print(f"{Colors.YELLOW}Using parent folder: {data_path.parent}{Colors.RESET}")
        data_path = data_path.parent

    # --- Model Selection ---
    print(f"\n{Colors.GREEN}--- Select Model Architecture ---{Colors.RESET}")
    print("1. nerfacto  (Default - Best for static real-world scenes)")
    print("2. splatfacto (Gaussian Splatting - Extremely fast rendering)")
    print("3. nerfacto-huge (Higher quality, requires more VRAM)")
    
    model_choice = input(f"{Colors.CYAN}Choice (default 1): {Colors.RESET}").strip()
    model_name = "nerfacto"
    if model_choice == '2': model_name = "splatfacto"
    elif model_choice == '3': model_name = "nerfacto-huge"

    print(f"\n{Colors.GREEN}--- Starting Training ({model_name}) ---{Colors.RESET}")
    print(f"{Colors.YELLOW}Use the link printed below to view training (http://localhost:7007).{Colors.RESET}")
    print("Press Ctrl+C to stop.")
    
    train_cmd = f"ns-train {model_name} --data \"{data_path}\""
    
    if (data_path / "transforms_train.json").exists():
        print(f"{Colors.CYAN}Detected Blender/Synthetic dataset.{Colors.RESET}")
        train_cmd += " blender-data"
        
    run_command(train_cmd)

def find_trained_models():
    output_dir = Path("outputs")
    if not output_dir.exists(): return []
    configs = list(output_dir.rglob("config.yml"))
    configs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return configs

def view_model():
    print(f"{Colors.GREEN}\n--- View Trained Model ---{Colors.RESET}")
    configs = find_trained_models()
    
    if not configs:
        print(f"{Colors.RED}No trained models found in 'outputs/'.{Colors.RESET}")
        input("Press Enter to continue...")
        return

    for i, config_path in enumerate(configs):
        parts = config_path.parts
        if len(parts) >= 4:
            print(f"{i + 1}. {parts[-4]} | {parts[-3]} | {parts[-2]}")
        else:
            print(f"{i + 1}. {config_path}")
            
    print("b. Back")

    sel = input(f"\n{Colors.CYAN}Select model # (or 'b'): {Colors.RESET}").strip()
    if sel.lower() == 'b': return

    try:
        idx = int(sel) - 1
        if 0 <= idx < len(configs):
            print(f"{Colors.YELLOW}Starting Viewer... (Open http://localhost:7007 in your browser){Colors.RESET}")
            view_cmd = f"ns-viewer --load-config \"{configs[idx]}\""
            run_command(view_cmd)
    except:
        pass

def main():
    while True:
        print(f"\n{Colors.GREEN}=============================================={Colors.RESET}")
        print(f"{Colors.GREEN}   NERF Studio Launcher (Advanced)   {Colors.RESET}")
        print(f"{Colors.GREEN}=============================================={Colors.RESET}")
        print("1. Train Model (on Existing Data)")
        print("2. Process Custom Data (Video/Images)")
        print("3. View Trained Model")
        print("4. Exit")
        
        choice = input(f"\n{Colors.CYAN}Enter choice: {Colors.RESET}").strip()
        
        if choice == "1": train_menu()
        elif choice == "2": 
            path = process_custom_data()
            if path:
                confirm = input(f"\n{Colors.YELLOW}Start training now? (y/n): {Colors.RESET}").lower()
                if confirm == 'y': train_model(path)
        elif choice == "3": view_model()
        elif choice == "4": break
        else: 
            print("Invalid choice.")
            time.sleep(1)

if __name__ == "__main__":
    main()