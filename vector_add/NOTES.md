# vector_add: worklog

## What I learned

### PCIe

- CPU and GPU each have their own RAM on a private bus. PCIe is the one road
  between them, which is why copies dominated here.
- A link is one device's fixed bundle of lanes, agreed at startup. Bytes are
  dealt across the lanes like cards, so they only work as a set.
