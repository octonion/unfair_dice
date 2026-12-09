"""Check every ordered nonempty support pair in {0,...,5}."""
from collections import defaultdict
from itertools import combinations

supports=[set(c) for k in range(1,7) for c in combinations(range(6),k)]
passes=0
for s in supports:
    for t in supports:
        differences, sums = defaultdict(set), defaultdict(set)
        for x in s:
            for y in t:
                differences[x-y].add(x)
                sums[x+y].add(x)
        image=set()
        condition=True
        nonconsecutive=0
        for w, xs in differences.items():
            for x,y in combinations(sorted(xs),2):
                if not any(x<z<y for z in xs):
                    continue
                nonconsecutive += 1
                total=x+y-w
                key=(total,x,y)
                assert key not in image and {x,y} <= sums[total]
                image.add(key)
                if not any(x<z<y for z in sums[total]):
                    condition=False
        if condition:
            assert len(image)==nonconsecutive
            assert len(differences)<=len(sums)
            passes+=1
print(f"PASS: {len(supports)**2} support pairs, {passes} satisfying the crossing criterion")
