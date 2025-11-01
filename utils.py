import os
import zipfile
import torch
import numpy as np
from transformers import AutoTokenizer

def load_thai_court_data(data_dir, tokenizer, train_split=0.9, max_tokens=None):
    print(f"Loading data from {data_dir}...")

    if os.path.isfile(data_dir) and data_dir.endswith('.zip'):
        with zipfile.ZipFile(data_dir, 'r') as zip_ref:
            temp_dir = './temp_data'
            zip_ref.extractall(temp_dir)
            data_dir = temp_dir

    txt_files = [f for f in os.listdir(data_dir) if f.endswith('.txt')]
    print(f"Found {len(txt_files)} text files")

    all_tokens = []
    chunk_size = 1000
    
    for i in range(0, len(txt_files), chunk_size):
        chunk_files = txt_files[i:i + chunk_size]
        print(f"Processing files {i+1}-{min(i+chunk_size, len(txt_files))} of {len(txt_files)}...")
        
        chunk_text = []
        for filename in chunk_files:
            filepath = os.path.join(data_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    text = f.read().strip()
                    if text: 
                        chunk_text.append(text)
            except Exception as e:
                print(f"Error reading {filename}: {e}")
        
        if chunk_text:
            combined = '\n\n'.join(chunk_text)
            print(f"  Tokenizing {len(combined)} characters...")
            tokens = tokenizer.encode(combined)
            all_tokens.extend(tokens)
            print(f"  Added {len(tokens)} tokens (total: {len(all_tokens)})")
            
            if max_tokens and len(all_tokens) >= max_tokens:
                print(f"Reached max_tokens limit of {max_tokens}")
                all_tokens = all_tokens[:max_tokens]
                break
        del chunk_text
        if 'combined' in locals():
            del combined
        if 'tokens' in locals():
            del tokens
            
    print(f"Total tokens: {len(all_tokens)}")
    
    all_tokens = np.array(all_tokens, dtype=np.int64)
    
    n = len(all_tokens)
    split_idx = int(train_split * n)
    train_data = all_tokens[:split_idx]
    val_data = all_tokens[split_idx:]
    
    print(f"Train tokens: {len(train_data)}")
    print(f"Val tokens: {len(val_data)}")
    
    return train_data, val_data


def load_thai_court_data_streaming(data_dir, tokenizer, train_split=0.9, max_docs=None):
    import os
    import torch
    import numpy as np
    from tqdm import tqdm

    print(f"Loading data from {data_dir} (streaming mode)...")

    # ✅ รองรับ zip
    if os.path.isfile(data_dir) and data_dir.endswith('.zip'):
        import zipfile
        with zipfile.ZipFile(data_dir, 'r') as zip_ref:
            temp_dir = './temp_data'
            zip_ref.extractall(temp_dir)
            data_dir = temp_dir

    # ✅ รวมรายชื่อไฟล์
    txt_files = [f for f in os.listdir(data_dir) if f.endswith('.txt')]
    if max_docs:
        print(f"Limiting to {max_docs} documents (out of {len(txt_files)})")
        txt_files = txt_files[:max_docs]

    print(f"Tokenizing {len(txt_files)} documents (streaming)...")

    train_tokens, val_tokens = [], []
    split_idx = int(len(txt_files) * train_split)

    for i, filename in enumerate(tqdm(txt_files)):
        filepath = os.path.join(data_dir, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                text = f.read().strip()
                if not text:
                    continue

                # ✅ tokenize ทีละไฟล์
                tokens = tokenizer.encode(text)

                if i < split_idx:
                    train_tokens.extend(tokens)
                else:
                    val_tokens.extend(tokens)

                # ✅ เคลียร์หน่วยความจำทุก 5000 ไฟล์
                if i % 5000 == 0 and i > 0:
                    torch.cuda.empty_cache()

        except Exception as e:
            print(f"Error reading {filename}: {e}")

    train_data = np.array(train_tokens, dtype=np.int64)
    val_data = np.array(val_tokens, dtype=np.int64)

    print(f"✅ Loaded {len(txt_files)} documents total.")
    print(f"✅ Train tokens: {len(train_data):,}")
    print(f"✅ Val tokens: {len(val_data):,}")

    return train_data, val_data



def get_tokenizer(model_name="airesearch/wangchanberta-base-att-spm-uncased"):
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model(model, filepath):
    torch.save(model.state_dict(), filepath)
    print(f"Model saved to {filepath}")


def load_model(model, filepath, device='cuda'):
    model.load_state_dict(torch.load(filepath, map_location=device))
    print(f"Model loaded from {filepath}")
    return model


def plot_losses(train_losses, val_losses, save_path=None):
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Train Loss', linewidth=2)
        plt.plot(val_losses, label='Validation Loss', linewidth=2)
        plt.xlabel('Evaluation Step')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    except ImportError:
        print("matplotlib not installed, skipping plot")


def get_device():
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = 'mps'
        print("Using MPS (Apple Silicon) device")
    else:
        device = 'cpu'
        print("Using CPU device")
    return device


def print_model_config(config):
    print("\n" + "="*50)
    print("Model Configuration:")
    print("="*50)
    for key, value in config.items():
        print(f"{key:20s}: {value}")
    print("="*50 + "\n")


def estimate_memory_usage(model, batch_size, seq_length):
    param_memory = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**3)
    activation_memory = (batch_size * seq_length * model.token_embd.embedding_dim * 4) / (1024**3)
    total_memory = param_memory + activation_memory
    
    print(f"\nMemory Estimate:")
    print(f"  Parameters: {param_memory:.2f} GB")
    print(f"  Activations: {activation_memory:.2f} GB")
    print(f"  Total: {total_memory:.2f} GB")
    
    return total_memory


def cleanup_temp_files(temp_dir='./temp_data'):
    import shutil
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
        print(f"Cleaned up {temp_dir}")


def generate_report_data(model, train_losses, val_losses, config, generated_samples):
    report = {
        'config': config,
        'num_parameters': count_parameters(model),
        'final_train_loss': train_losses[-1] if train_losses else None,
        'final_val_loss': val_losses[-1] if val_losses else None,
        'min_val_loss': min(val_losses) if val_losses else None,
        'generated_samples': generated_samples,
    }
    return report