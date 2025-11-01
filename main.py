import torch
from model import GPTModel
from train import train
from generate import generate_text, interactive_generation
from utils import (
    load_thai_court_data,
    load_thai_court_data_streaming,
    get_tokenizer,
    count_parameters,
    save_model,
    load_model,
    plot_losses,
    get_device,
    print_model_config,
)

def main():
    config = {
        'n_embd': 384,         
        'n_head': 8,           
        'n_layer': 6,          
        'block_size': 128,     
        'dropout': 0.2,

        'batch_size': 16,
        'max_iters': 90000,
        'learning_rate': 0.0005,
        'weight_decay': 0.1,
        'grad_clip': 1.0,
        'warmup_iters': 1000,
        'lr_decay_iters': 15000,
        'min_lr': 0.0001,
        
        'eval_interval': 500,
        'eval_iters': 100, 
        
        'data_dir': './summaries',
        'checkpoint_dir': './checkpoints',
        'output_dir': './outputs',
    }
    
    print_model_config(config)

    device = get_device()

    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        mem_total = torch.cuda.get_device_properties(0).total_memory / 1e9
        mem_reserved = torch.cuda.memory_reserved(0) / 1e9
        mem_allocated = torch.cuda.memory_allocated(0) / 1e9
        print(f"  GPU Memory: {mem_total:.2f} GB total")
        print(f"  Reserved: {mem_reserved:.2f} GB, Allocated: {mem_allocated:.2f} GB")
    
    tokenizer = get_tokenizer("airesearch/wangchanberta-base-att-spm-uncased")
    vocab_size = tokenizer.vocab_size
    print(f"Vocabulary size: {vocab_size}")


    train_data, val_data = load_thai_court_data_streaming( 
        config['data_dir'],
        tokenizer,
        train_split=0.9,
        max_docs=130000 
    )

    print("\nInitializing model...")
    model = GPTModel(
        vocab_size=vocab_size,
        n_embd=config['n_embd'],
        n_head=config['n_head'],
        n_layer=config['n_layer'],
        block_size=config['block_size'],
        dropout=config['dropout'],
    )
    model = model.to(device)
    
    num_params = count_parameters(model)
    print(f"Model has {num_params:,} trainable parameters")

    if device == 'cuda':
        torch.cuda.empty_cache()
        mem_allocated = torch.cuda.memory_allocated(0) / 1e9
        print(f"Model allocated: {mem_allocated:.2f} GB")
    
    print("\n" + "="*50)
    print("Starting Training")
    print("="*50)
    
    try:
        training_stats = train(model, train_data, val_data, config, device)
        
        save_model(model, './outputs/final_model.pt')

        plot_losses(
            training_stats['train_losses'],
            training_stats['val_losses'],
            save_path='./outputs/loss_curve.png'
        )
        
        print("\n" + "="*50)
        print("Generating Samples")
        print("="*50)
        
        model.eval()

        print("\n--- Sample 1: Default settings ---")
        sample1 = generate_text(
            model, tokenizer,
            prompt="จำเลย",
            max_new_tokens=100,  
            temperature=1.0,
            device=device
        )
        print(sample1)
        
        print("\n--- Sample 2: Lower temperature ---")
        sample2 = generate_text(
            model, tokenizer,
            prompt="ผู้เสียหาย",
            max_new_tokens=100,
            temperature=0.8,
            device=device
        )
        print(sample2)
        
        print("\n--- Sample 3: With top-k sampling ---")
        sample3 = generate_text(
            model, tokenizer,
            prompt="ศาลฎีกา",
            max_new_tokens=100,
            temperature=1.0,
            top_k=50,
            device=device
        )
        print(sample3)

        print("\n" + "="*50)
        user_input = input("Enter interactive mode? (y/n): ")
        if user_input.lower() == 'y':
            interactive_generation(model, tokenizer, device)
        
        print("\n" + "="*50)
        print("Training Complete!")
        print("="*50)
        
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("\n CUDA Out of Memory Error!")
            print("Try these solutions:")
            print("  1. Reduce batch_size further (try 8 or 4)")
            print("  2. Reduce block_size (try 64)")
            print("  3. Reduce model size (n_embd=128, n_layer=3)")
            print("  4. Reduce max_docs (try 1000)")
            if device == 'cuda':
                torch.cuda.empty_cache()
        raise


if __name__ == "__main__":
    main()