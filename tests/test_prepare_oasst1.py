from brain.prepare_oasst1 import make_pairs

def test_oasst1_pairs_reconstruct_context_and_filter_bad_records():
    rows = [
        {"message_id":"u1","parent_id":None,"role":"prompter","lang":"en",
         "text":"What is gravity?","deleted":False,"review_result":True},
        {"message_id":"a1","parent_id":"u1","role":"assistant","lang":"en",
         "text":"Gravity attracts masses.","deleted":False,"review_result":True},
        {"message_id":"u2","parent_id":"a1","role":"prompter","lang":"en",
         "text":"Explain simply.","deleted":False,"review_result":True},
        {"message_id":"a2","parent_id":"u2","role":"assistant","lang":"en",
         "text":"It pulls things together.","deleted":False,"review_result":True},
        {"message_id":"a3","parent_id":"u2","role":"assistant","lang":"en",
         "text":"Bad answer.","deleted":True,"review_result":False},
    ]
    pairs = list(make_pairs(rows))
    assert len(pairs) == 2
    assert pairs[0]["context"] == "USER: What is gravity?"
    assert pairs[0]["response"] == "Gravity attracts masses."
    assert pairs[1]["context"].endswith("USER: Explain simply.")
    assert "ASSISTANT: Gravity attracts masses." in pairs[1]["context"]
