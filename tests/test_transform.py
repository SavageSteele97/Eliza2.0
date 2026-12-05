from eliza.core import ElizaScript

def test_pronoun_transform_does_not_reverse_itself():
    assert ElizaScript._transform("I AM YOUR FRIEND") == "YOU ARE MY FRIEND"
    assert ElizaScript._transform("YOU ARE MY FRIEND") == "I ARE YOUR FRIEND"
