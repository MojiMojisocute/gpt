import torch
from model import GPTModel
from generate import generate_text, generate_streaming, interactive_generation
from utils import get_tokenizer, get_device, load_model

def test_model(model_path='./outputs/final_model.pt'):
    """ทดสอบโมเดลที่เทรนแล้ว - ใช้ prompt ที่เหมาะสมกับ text generator"""
    
    print("="*50)
    print("Loading Model for Testing")
    print("="*50)
    
    device = get_device()
    
    # โหลด tokenizer
    tokenizer = get_tokenizer("airesearch/wangchanberta-base-att-spm-uncased")
    vocab_size = tokenizer.vocab_size
    
    # สร้างโมเดล (ต้องใช้ config เดียวกับตอนเทรน)
    model = GPTModel(
        vocab_size=vocab_size,
        n_embd=384,  # ⚠️ แก้ให้ตรงกับโมเดลที่เทรน
        n_head=8,
        n_layer=6,
        block_size=128,
        dropout=0.2,
    )
    
    # โหลด weights
    model = load_model(model, model_path, device)
    model = model.to(device) 
    model.eval()
    
    print("\n" + "="*50)
    print("Testing Generation (Text Continuation Style)")
    print("="*50)
    
    # ✅ Prompts ที่ดี: ให้โมเดลต่อประโยค
    test_prompts = [
        # รูปแบบที่ 1: เริ่มต้นประโยคคำพิพากษา
        "วินิจฉัยแล้วเห็นว่า",
        "ศาลฎีกาวินิจฉัยว่า",
        "พิเคราะห์แล้ว",
        
        # รูปแบบที่ 2: เริ่มต้นด้วยบุคคลในคดี
        "จำเลยได้กระทำการโดย",
        "โจทก์ฟ้องว่า",
        "ผู้เสียหายแถลงว่า",
        
        # รูปแบบที่ 3: ประโยคกฎหมาย
        "ตามประมวลกฎหมายแพ่ง",
        "การกระทำของจำเลยเป็นความผิด",
        
        # รูปแบบที่ 4: ผลคำพิพากษา
        "คำพิพากษาศาลชั้นต้น",
        "ให้จำเลยชำระเงิน"
    ]
    
    print("\n🎯 ตัวอย่างที่ 1: Legal Text Continuation (Temperature 0.7)")
    print("="*50)
    for i, prompt in enumerate(test_prompts[:3], 1):
        print(f"\n[{i}] Prompt: \"{prompt}\"")
        print("Output: ", end='')
        text = generate_text(
            model, tokenizer,
            prompt=prompt,
            max_new_tokens=80,
            temperature=0.7,
            device=device
        )
        print(text)
        print("-"*50)
    
    print("\n🎯 ตัวอย่างที่ 2: Character Focus (Temperature 0.6)")
    print("="*50)
    for i, prompt in enumerate(test_prompts[3:6], 1):
        print(f"\n[{i}] Prompt: \"{prompt}\"")
        print("Output: ", end='')
        text = generate_text(
            model, tokenizer,
            prompt=prompt,
            max_new_tokens=80,
            temperature=0.6,
            device=device
        )
        print(text)
        print("-"*50)
    
    print("\n🎯 ตัวอย่างที่ 3: High Quality (Low Temp + Top-k)")
    print("="*50)
    for i, prompt in enumerate(test_prompts[6:8], 1):
        print(f"\n[{i}] Prompt: \"{prompt}\"")
        print("Output: ", end='')
        text = generate_text(
            model, tokenizer,
            prompt=prompt,
            max_new_tokens=80,
            temperature=0.5,
            top_k=40,
            device=device
        )
        print(text)
        print("-"*50)
    
    print("\n🎯 ตัวอย่างที่ 4: Streaming Generation")
    print("="*50)
    prompt = test_prompts[8]
    print(f"\nPrompt: \"{prompt}\"")
    print("Output: ", end='')
    generate_streaming(
        model, tokenizer,
        prompt=prompt,
        max_new_tokens=100,
        temperature=0.7,
        top_k=50,
        device=device
    )
    
    # Interactive mode
    print("\n" + "="*50)
    user_input = input("\n💬 ต้องการเข้าสู่ Interactive Mode? (y/n): ")
    if user_input.lower() == 'y':
        print("\n💡 เคล็ดลับ:")
        print("  - ใช้ประโยคเริ่มต้นที่คล้ายคำพิพากษา")
        print("  - ตัวอย่าง: 'วินิจฉัยแล้วเห็นว่า', 'จำเลยได้กระทำ'")
        print("  - ใช้ temp 0.5-0.7 สำหรับคุณภาพดี")
        print("  - tokens 50-100 เหมาะสมที่สุด")
        interactive_generation(
            model, tokenizer, device,
            max_new_tokens=100,
            temperature=0.7,
            top_k=50
        )


def test_qa_style():
    """ทดสอบรูปแบบคำถาม-คำตอบ (Q&A Prompt Engineering)"""
    
    print("="*50)
    print("Q&A Style Testing (Prompt Engineering)")
    print("="*50)
    
    device = get_device()
    tokenizer = get_tokenizer("airesearch/wangchanberta-base-att-spm-uncased")
    
    model = GPTModel(
        vocab_size=tokenizer.vocab_size,
        n_embd=384,
        n_head=8,
        n_layer=6,
        block_size=128,
        dropout=0.2,
    )
    model = load_model(model, './outputs/final_model.pt', device)
    model.eval()
    
    # ✅ รูปแบบ Q&A ที่ดีกว่า: ให้บริบทเป็นคำพิพากษา
    qa_prompts = [
        # แทนที่จะถามตรงๆ ให้เริ่มต้นประโยคแบบคำพิพากษา
        {
            'question': 'จำเลยคือใคร?',
            'prompt': 'คำอธิบาย จำเลย หมายถึง',
            'description': 'นิยามคำศัพท์'
        },
        {
            'question': 'เมื่อเป็นหนี้แล้วจะเกิดอะไรขึ้น?',
            'prompt': 'เมื่อลูกหนี้ไม่ชำระหนี้ เจ้าหนี้มีสิทธิ',
            'description': 'สิทธิของเจ้าหนี้'
        },
        {
            'question': 'ศาลมีอำนาจอะไร?',
            'prompt': 'ศาลมีอำนาจในการ',
            'description': 'อำนาจศาล'
        },
        {
            'question': 'การอุทธรณ์คืออะไร?',
            'prompt': 'การอุทธรณ์เป็นขั้นตอนที่',
            'description': 'อธิบายขั้นตอน'
        }
    ]
    
    for i, item in enumerate(qa_prompts, 1):
        print(f"\n{'='*50}")
        print(f"[{i}] คำถามเดิม: {item['question']}")
        print(f"    ({item['description']})")
        print(f"    Prompt ที่ดีกว่า: \"{item['prompt']}\"")
        print(f"{'='*50}")
        print("Output: ", end='')
        
        text = generate_text(
            model, tokenizer,
            prompt=item['prompt'],
            max_new_tokens=80,
            temperature=0.5,
            top_k=40,
            device=device
        )
        print(text)


def compare_temperatures():
    """เปรียบเทียบผลลัพธ์จาก temperature ต่างๆ"""
    
    print("="*50)
    print("Temperature Comparison")
    print("="*50)
    
    device = get_device()
    tokenizer = get_tokenizer("airesearch/wangchanberta-base-att-spm-uncased")
    
    model = GPTModel(
        vocab_size=tokenizer.vocab_size,
        n_embd=384,
        n_head=8,
        n_layer=6,
        block_size=128,
        dropout=0.2,
    )
    model = load_model(model, './outputs/final_model.pt', device)
    model.eval()
    
    prompt = "วินิจฉัยแล้วเห็นว่า จำเลยได้กระทำการ"
    temperatures = [0.3, 0.5, 0.7, 0.9, 1.2]
    
    print(f"\nPrompt: \"{prompt}\"\n")
    
    for temp in temperatures:
        print(f"\n{'='*50}")
        print(f"Temperature: {temp}")
        print(f"{'='*50}")
        
        text = generate_text(
            model, tokenizer,
            prompt=prompt,
            max_new_tokens=80,
            temperature=temp,
            top_k=50,
            device=device
        )
        print(text)


def compare_checkpoints():
    """เปรียบเทียบ checkpoints ต่างๆ"""
    
    print("="*50)
    print("Comparing Checkpoints")
    print("="*50)
    
    device = get_device()
    tokenizer = get_tokenizer("airesearch/wangchanberta-base-att-spm-uncased")
    
    checkpoints = [
        ('./checkpoints/ckpt_500.pt', 'Early (500 steps)'),
        ('./checkpoints/ckpt_5000.pt', 'Mid (5,000 steps)'),
        ('./checkpoints/ckpt_15000.pt', 'Late (15,000 steps)'),
        ('./outputs/final_model.pt', 'Final (90,000 steps)')
    ]
    
    prompt = "วินิจฉัยแล้วเห็นว่า"
    
    print(f"\nPrompt: \"{prompt}\"\n")
    
    for ckpt_path, label in checkpoints:
        print(f"\n{'='*50}")
        print(f"Checkpoint: {label}")
        print(f"Path: {ckpt_path}")
        print(f"{'='*50}")
        
        try:
            model = GPTModel(
                vocab_size=tokenizer.vocab_size,
                n_embd=384,
                n_head=8,
                n_layer=6,
                block_size=128,
                dropout=0.2,
            )
            
            checkpoint = torch.load(ckpt_path, map_location=device)
            if 'model' in checkpoint:
                model.load_state_dict(checkpoint['model'])
                train_loss = checkpoint.get('train_loss', 'N/A')
                print(f"Training Loss: {train_loss}")
            else:
                model.load_state_dict(checkpoint)
            
            model = model.to(device)
            model.eval()
            
            text = generate_text(
                model, tokenizer,
                prompt=prompt,
                max_new_tokens=80,
                temperature=0.7,
                device=device
            )
            print(f"\nOutput:\n{text}")
            
        except Exception as e:
            print(f"❌ Error loading {ckpt_path}: {e}")


def batch_test(prompts_file=None):
    """ทดสอบหลายๆ prompt พร้อมกัน"""
    
    device = get_device()
    tokenizer = get_tokenizer("airesearch/wangchanberta-base-att-spm-uncased")
    
    model = GPTModel(
        vocab_size=tokenizer.vocab_size,
        n_embd=384,
        n_head=8,
        n_layer=6,
        block_size=128,
        dropout=0.2,
    )
    model = load_model(model, './outputs/final_model.pt', device)
    model.eval()
    
    # ✅ Prompts ที่ดี: รูปแบบต่อประโยค
    if prompts_file:
        with open(prompts_file, 'r', encoding='utf-8') as f:
            prompts = [line.strip() for line in f if line.strip()]
    else:
        prompts = [
            "วินิจฉัยแล้วเห็นว่า จำเลยได้",
            "ศาลฎีกาวินิจฉัยว่า",
            "โจทก์ฟ้องว่า จำเลย",
            "พิเคราะห์แล้ว ข้อเท็จจริง",
            "จำเลยแก้ว่า",
            "ผู้เสียหายให้การว่า",
            "ตามประมวลกฎหมาย",
            "คำพิพากษาศาลชั้นต้นให้",
            "พยานหลักฐานแสดงว่า",
            "การกระทำของจำเลยเป็น"
        ]
    
    print("="*50)
    print(f"Batch Testing with {len(prompts)} prompts")
    print("="*50)
    
    results = []
    for i, prompt in enumerate(prompts, 1):
        print(f"\n[{i}/{len(prompts)}]")
        print(f"Prompt: \"{prompt}\"")
        print("-"*50)
        
        text = generate_text(
            model, tokenizer,
            prompt=prompt,
            max_new_tokens=80,
            temperature=0.7,
            top_k=50,
            device=device
        )
        
        print(text)
        results.append({'prompt': prompt, 'output': text})
    
    # บันทึกผลลัพธ์
    output_file = './outputs/batch_test_results.txt'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("GPT Model - Batch Test Results\n")
        f.write("="*70 + "\n\n")
        
        for i, result in enumerate(results, 1):
            f.write(f"[{i}] Prompt: {result['prompt']}\n")
            f.write(f"Output:\n{result['output']}\n")
            f.write("-"*70 + "\n\n")
    
    print(f"\n✅ Results saved to {output_file}")


def create_sample_prompts():
    """สร้างไฟล์ตัวอย่าง prompts ที่ดี"""
    
    prompts = """วินิจฉัยแล้วเห็นว่า
ศาลฎีกาวินิจฉัยว่า
พิเคราะห์แล้ว
จำเลยได้กระทำการโดย
โจทก์ฟ้องว่า จำเลย
ผู้เสียหายแถลงว่า
ตามประมวลกฎหมายแพ่ง
คำพิพากษาศาลชั้นต้น
การกระทำของจำเลยเป็นความผิด
ให้จำเลยชำระเงิน
พยานหลักฐานแสดงว่า
จำเลยได้ยื่นอุทธรณ์
ศาลชั้นต้นพิพากษาว่า
โจทก์มีสิทธิได้รับ
การกระทำดังกล่าวเป็น
จำเลยแก้ข้อกล่าวหาว่า
ข้อเท็จจริงปรากฏว่า
ตามที่โจทก์ฟ้อง
เมื่อพิจารณาแล้ว
ศาลเห็นว่า"""
    
    output_file = './outputs/sample_prompts.txt'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(prompts)
    
    print(f"✅ Sample prompts saved to {output_file}")
    print("\nUsage:")
    print(f"  python test_model.py batch {output_file}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == 'compare':
            compare_checkpoints()
        elif command == 'batch':
            prompts_file = sys.argv[2] if len(sys.argv) > 2 else None
            batch_test(prompts_file)
        elif command == 'qa':
            test_qa_style()
        elif command == 'temp':
            compare_temperatures()
        elif command == 'create-prompts':
            create_sample_prompts()
        else:
            print(f"❌ Unknown command: {command}")
            print("\nUsage:")
            print("  python test_model.py              - Basic testing")
            print("  python test_model.py compare      - Compare checkpoints")
            print("  python test_model.py batch [file] - Batch testing")
            print("  python test_model.py qa           - Q&A style testing")
            print("  python test_model.py temp         - Compare temperatures")
            print("  python test_model.py create-prompts - Create sample prompts file")
    else:
        test_model()