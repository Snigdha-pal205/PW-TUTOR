"""Match the opening narration to printed words on the supplied question."""

from difflib import SequenceMatcher
import re

from speech_evidence import words_with_times


WORD = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+", re.UNICODE)
ALIASES = dict(zip("zero one two three four five six seven eight nine ten".split(), map(str, range(11))))
ALIASES.update(dict(zip("eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
                        map(str, range(11, 21)))))
ALIASES.update({"kilogram": "kg", "kilograms": "kg", "degrees": "degree", "thirty": "30"})
ALIASES.update({"meter":"m","meters":"m","metre":"m","metres":"m",
                "ampere":"a","amperes":"a","amps":"a","volt":"v","volts":"v"})


def words(text):
    return [ALIASES.get(term, term) for term in WORD.findall(text.casefold().replace("°", " degree"))]


def reading_matches(lines, transcript, stop):
    """Match an opening reading in order, preserving the timestamp of each matched word."""
    printed = [(term, word["box"], line["box"]["y1"])
               for line in lines
               for word in line.get("words", ())
               for term in words(word["text"])]
    spoken = []
    for phrase in transcript:
        spoken.extend((term, time / 1000) for value, time in words_with_times(phrase)
                      if time / 1000 < stop for term in words(value))
        if phrase["offsets"]["to"] / 1000 >= stop:
            break
    if not printed or not spoken:
        return []
    matcher = SequenceMatcher(None, [item[0] for item in printed], [item[0] for item in spoken], autojunk=False)
    blocks = matcher.get_matching_blocks()
    reliable = [block for block in blocks if block.size >= 2]
    if sum(block.size for block in reliable) < min(5, len(printed)):
        return []
    first = reliable[0]
    if spoken[first.b][1] > 15:
        return []
    targets = []
    for block in reliable:
        if targets and spoken[block.b][1] - targets[-1][0] > 4:
            break
        for i in range(block.size):
            _, box, baseline = printed[block.a + i]
            time = spoken[block.b + i][1]
            if not targets or (time > targets[-1][0] and box != targets[-1][1]):
                targets.append((time, box, baseline))
    return targets


def given_question_marks(lines, transcript, stop):
    """Locate numeric givens in the original question and their spoken reading."""
    aligned = reading_matches(lines, transcript, stop)
    spoken = [(value, time/1000) for phrase in transcript
              for value,time in words_with_times(phrase) if time/1000 < stop]
    result = []
    for line in lines:
        if re.match(r"\s*\((?:[A-Ea-e]|[1-9])\)",line["text"]):
            continue
        row = line.get("words",[])
        index = 0
        while index < len(row):
            if not re.search(r"\d",row[index]["text"]):
                index += 1
                continue
            first,last = index,index+1
            if first >= 2 and row[first-1]["text"] in ("=","≈"):
                first -= 2
            while last < len(row):
                token = row[last]["text"].strip(".,;:")
                if re.search(r"\d",token) or token in ("x","×","π","pi","^","/","−","-"):
                    last += 1
                elif token.isalpha() and len(token) <= 7:
                    last += 1
                    break
                else:
                    break
            selected = row[first:last]
            values = {re.sub(r"[:·-]",".",number) for word in selected
                      for number in re.findall(r"\d+(?:[.:·-]\d+)?",word["text"])}
            times = [time for value,time in spoken if value.strip(".,;:()") in values]
            if not times:
                times = [time for time,box,_ in aligned if any(box==word["box"] for word in selected)]
            if times:
                boxes = [word["box"] for word in selected]
                result.append((min(times),{key:reduce(box[key] for box in boxes)
                              for key,reduce in (("x0",min),("y0",min),("x1",max),("y1",max))}))
            index = last
    return result

