// Trivial CPU-saturating busy loop used only to emulate N concurrent "tool
// worker" processes for the task (c) contention benchmark. No I/O, no
// allocation in the loop -- just burns one core until killed (SIGTERM).
volatile long counter = 0;
int main() {
    for (;;) {
        counter++;
    }
    return 0;
}
