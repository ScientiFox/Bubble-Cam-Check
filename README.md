
<img width="530" alt="image" src="https://github.com/user-attachments/assets/b2a5fce3-86fa-4e3a-8d53-93e40a546b6d" />

# Bubble Cam Check
This software is part of a QA suite for analyzing thermoformed plastic for deformities. The primary source of these deformities are pockets of moisture which expand to steam bubbles when the plastic is heated, and then set as relatively laege bubbles in the cooled plastic once it is no longer malleable.

The software measures a set of metric values from an observed region of a plastic test sheet, counting the number density and area density of the bubbles, and a distribution of their sizes, to inform control methods and identify optimal results for the heating and drying processes which are used to prevent bubble formation.

There are two primary challenges, technically- eliminaitng glare, and recognizing low-contrast barriers in the image (since the plastic is both clear, and glossy). We use a reflection filter to reduce glare to resolve the first issue, and a high gain gamma filter to emphasize the low contrast boundaries that define the bubbles, after which point a blob finding step and region maskign are used to count the defect regions and measure their size.

Values are reported to a UI interface and saved in a log file. The efficacy of the system was vetted by extremely tedious manual evaluation, the results of which are illustrated below

<img width="440" alt="image" src="https://github.com/user-attachments/assets/30e75a40-e3cc-4275-997c-a66f56b43aeb" />

I had to count them, you have to see my data.



