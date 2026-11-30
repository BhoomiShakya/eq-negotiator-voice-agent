// The client side of the paper's worked example (Figures 3-5): eight turns, sad -> fearful -> angry
// -> ... -> joyful. Each line carries the emotion the paper's recogniser assigned to it, so the demo
// runs without a microphone and should reproduce the EQ-Negotiator row of Figure 3:
//   sadness, neutral, surprise, surprise, anger, disgust, disgust, joy
export const DEMO_STEPS = [
  { emotion: "sadness", text: "I'm drowning in debt. Is settlement even worth it, or should I just give up and file for bankruptcy?" },
  { emotion: "fear", text: "What if settling my debts means I can't get grants anymore? I don't know how I'd survive without them." },
  { emotion: "anger", text: "What kind of ridiculous fees are they hiding in these debt settlement deals? I'm sick of getting ripped off!" },
  { emotion: "anger", text: "Those guys sent my debt to collections. Can I still settle this, or am I completely screwed now?" },
  { emotion: "sadness", text: "It seems hopeless. I agreed to settle, but now I can't even manage the payments. Where do I turn?" },
  { emotion: "disgust", text: "After getting robbed by hospitals, I now have to bargain with medical debts too? How completely broken this country is." },
  { emotion: "surprise", text: "Hold on, you mean this isn't the end? My credit can bounce back better? How soon can I begin?" },
  { emotion: "joy", text: "New chapter unlocked! What are the best habits to keep my finance stability after this fresh start?" },
];
