# Dataset Exploration Notes

## ROCStories

### Source
- Original: https://cs.rochester.edu/nlp/rocstories/ (requires Google form)
- HuggingFace: `shawon/rocstories-combined` (98,161 stories), `igormorgado/ROCStories2018` (55,807 stories)

### Format
- Each story: 5 sentences (4 context + 1 ending)
- Story Cloze Test: given 4 sentences + 2 candidate 5th sentences, pick the coherent ending
- Binary classification: 1 = correct/coherent ending, 0 = incorrect/incoherent ending

### Structure (as stored in local JSON files downloaded by this project)
```
{
    "storyid": "...",
    "storytitle": "",
    "sentence1": "...",
    "sentence2": "...",
    "sentence3": "...",
    "sentence4": "...",
    "sentence5": "...",
    "sentenceE": "..."
}
```
- `sentence5`: the correct / coherent ending
- `sentenceE`: the incorrect / incoherent ending (used for cloze test negative examples)

### Splits
- Combined dataset: train/test split (80:20)
- Story Cloze Test: separate validation (1,871) and test (1,871) for 2016
- 2018 version: validation (1,571) and test (1,571)

### Coherent vs Incoherent
- Coherent: 4-sentence context + correct 5th sentence (logical continuation)
- Incoherent: same context + wrong 5th sentence (topically similar but logically wrong)
- Both endings are designed to be plausible individually, making this a hard discrimination task

### Preprocessing Observations
- Sentences are informal, conversational language
- Some stories contain typos or informal spelling
- No explicit paragraph formatting needed (stories are short)
- Can create sentence ordering variants by shuffling sentences 1-4

---

## DiscoEval

### Source
- GitHub: https://github.com/ZeweiChu/DiscoEval
- HuggingFace: `OfekGlick/DiscoEval`

### Task Groups (7 total, most relevant for coherence)

#### Discourse Coherence (DC)
- **DCwiki**: 6-sentence sequences from Wikipedia, one sentence replaced with distractor from similar-topic article
- **DCchat**: 6-sentence sequences from Ubuntu IRC, one sentence replaced from different conversation
- Binary: 1 = coherent, 0 = incoherent (distractor inserted)
- Balanced datasets

#### Binary Sentence Ordering (BSO)
- **BSOrocstory**: Is the sentence order correct? (ROCStories domain)
- **BSOwiki**: Is the sentence order correct? (Wikipedia domain)
- **BSOarxiv**: Is the sentence order correct? (ArXiv domain)
- Binary: 1 = correct order, 0 = shuffled

### Splits
All tasks pre-split into train/validation/test:
| Task | Train | Valid | Test |
|------|-------|-------|------|
| DCwiki | 10,000 | 4,000 | 4,000 |
| DCchat | 5,816 | 1,834 | 2,418 |
| BSOrocstory | 20,000 | 8,000 | 8,000 |
| BSOwiki | 20,000 | 8,000 | 8,000 |
| BSOarxiv | 20,000 | 8,000 | 8,000 |

### Coherent vs Incoherent Structure
- **DC tasks**: Incoherence created by replacing one sentence (positions 2-5) with a topically similar but contextually wrong sentence
- **BSO tasks**: Incoherence created by shuffling sentence order
- This means DC tests entity/topic continuity, BSO tests ordering sensitivity

### Ranking Formats
- BSO tasks can be used for ranking: given multiple orderings, find the correct one
- SP (Sentence Positioning) tasks: rank possible positions for a displaced sentence

### Preprocessing Observations
- Wikipedia text is formal, well-structured
- IRC chat is informal, may contain technical jargon
- ArXiv text is academic, domain-specific
- Sentence boundaries are pre-segmented in the dataset
- No need for sentence splitting

---

## Unified Format

All datasets are normalized to:
```python
{
    "sentences": List[str],      # ordered list of sentences
    "label": int,                # 1 = coherent, 0 = incoherent
    "task": str,                 # dataset/task identifier
    "split": str,                # "train", "validation", "test"
    "metadata": dict             # source info, original fields
}
```
