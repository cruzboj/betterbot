import json
import re

import numpy as np
import pandas as pd

from src.tools.signal_page import signal_page


def test_page_carries_the_scores_and_stays_valid():
    table = pd.DataFrame({"a": [1.5, np.nan], "b": [2.0, 3.0]})
    page = signal_page({"run": table}, [np.nan, 2], ["</script><b>", "x"], {"g": ["b", "a"]},
                       {key: {"name": key, "how": key} for key in "ab"}, "story")
    data = json.loads(re.search(r'id="data">(.*?)</script>', page, re.S).group(1))
    assert data["runs"]["run"] == {"b": [2.0, 3.0], "a": [1.5, None]}
    assert data["votes"] == [None, 2]
    assert data["expressions"][0] == "</script><b>"
