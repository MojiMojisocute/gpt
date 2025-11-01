import torch
import torch.nn.functional as F
from torch.amp import autocast

@torch.inference_mode() 
def generate_text(model, tokenizer, prompt="", max_new_tokens=100, 
                 temperature=1.0, top_k=None, top_p=None, device='cuda'):
    
    model.eval()
    
    if prompt:
        input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device, non_blocking=True)
    else:
        bos_token_id = getattr(tokenizer, 'bos_token_id', 0)
        input_ids = torch.tensor([[bos_token_id]], dtype=torch.long, device=device)
    
    with autocast('cuda', dtype=torch.bfloat16):
        generated_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )
    
    generated_text = tokenizer.decode(generated_ids[0].tolist(), skip_special_tokens=True)
    
    return generated_text


@torch.inference_mode()
def batch_generate(model, tokenizer, prompts, max_new_tokens=100, 
                   temperature=1.0, top_k=None, device='cuda'):
    
    model.eval()
    
    if prompts:
        encoded = tokenizer(prompts, return_tensors='pt', padding=True, truncation=True)
        input_ids = encoded['input_ids'].to(device, non_blocking=True)
    else:
        bos_token_id = getattr(tokenizer, 'bos_token_id', 0)
        input_ids = torch.full((len(prompts), 1), bos_token_id, dtype=torch.long, device=device)

    with autocast('cuda', dtype=torch.bfloat16):
        for _ in range(max_new_tokens):
            idx_cond = input_ids if input_ids.size(1) <= model.block_size else input_ids[:, -model.block_size:]
            
            logits = model(idx_cond)
            logits = logits[:, -1, :] / temperature
            
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
                
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat((input_ids, idx_next), dim=1)
    
    generated_texts = tokenizer.batch_decode(input_ids.tolist(), skip_special_tokens=True)
    
    return generated_texts


@torch.inference_mode()
def generate_streaming(model, tokenizer, prompt="", max_new_tokens=100,
                      temperature=1.0, top_k=None, device='cuda'):
    
    model.eval()
    
    if prompt:
        input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device, non_blocking=True)
        print(prompt, end='', flush=True)
    else:
        bos_token_id = getattr(tokenizer, 'bos_token_id', 0)
        input_ids = torch.tensor([[bos_token_id]], dtype=torch.long, device=device)
    
    with autocast('cuda', dtype=torch.bfloat16):
        for _ in range(max_new_tokens):
            idx_cond = input_ids if input_ids.size(1) <= model.block_size else input_ids[:, -model.block_size:]
            
            logits = model(idx_cond)
            logits = logits[:, -1, :] / temperature
            
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat((input_ids, idx_next), dim=1)
            
            next_token = tokenizer.decode(idx_next[0].tolist(), skip_special_tokens=True)
            print(next_token, end='', flush=True)
    
    print()


def interactive_generation(model, tokenizer, device='cuda', 
                          max_new_tokens=150, temperature=0.8, top_k=50):
    
    print("\n" + "="*50)
    print("Generation Mode")
    print("="*50)
    print("Commands:")
    print("  - Type your prompt and press Enter")
    print("  - 'quit' or 'exit' to stop")
    print("  - 'temp X' to set temperature (e.g., 'temp 0.5')")
    print("  - 'tokens X' to set max tokens (e.g., 'tokens 200')")
    print("="*50 + "\n")
    
    # Don't compile for interactive mode to avoid CUDA graph issues
    compile_attempted = False
    if hasattr(torch, 'compile') and not hasattr(model, '_compiled') and not compile_attempted:
        print("⚠ Skipping compilation for interactive mode...")
        compile_attempted = True
    
    while True:
        try:
            prompt = input("Prompt: ").strip()
            
            if not prompt or prompt.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            if prompt.startswith('temp '):
                temperature = float(prompt.split()[1])
                print(f"Temperature set to {temperature}")
                continue
            
            if prompt.startswith('tokens '):
                max_new_tokens = int(prompt.split()[1])
                print(f"Max tokens set to {max_new_tokens}")
                continue

            print(f"\n🤖 Generated: ", end='')
            generate_streaming(
                model, tokenizer, 
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                device=device
            )
            print()
            
        except KeyboardInterrupt:
            print("\n Goodbye!")
            break
        except Exception as e:
            print(f"\n Error: {e}")


@torch.inference_mode()
def generate_with_kv_cache(model, tokenizer, prompt="", max_new_tokens=100,
                           temperature=1.0, top_k=None, device='cuda'):
    model.eval()
    
    if prompt:
        input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    else:
        bos_token_id = getattr(tokenizer, 'bos_token_id', 0)
        input_ids = torch.tensor([[bos_token_id]], dtype=torch.long, device=device)
    
    generated_ids = model.generate(input_ids, max_new_tokens=max_new_tokens,
                                   temperature=temperature, top_k=top_k)
    
    generated_text = tokenizer.decode(generated_ids[0].tolist(), skip_special_tokens=True)
    
    return generated_text